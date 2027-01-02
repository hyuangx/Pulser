"""Pulser V6mom (523.5M + 188.74 MB Key-Addressed MoM v2) Production WSD Pretraining Script.

Built for multi-week continuous runs with 100% ZERO-LOSS maintenance pause & exact resume:
  - Architecture: Pulser V6mom (18L Hard 0/1 ALIF + 9B x 32-slot Key-Addressed MoM v2 + Chunkwise TC)
  - Schedule: WSD (Warmup -> Stable Constant LR Plateau -> Optional Forkable Cooldown + 4K/8K Extension)
  - Zero-Loss Pause: Handles SIGTERM, SIGINT, and sentinel file `STOP_AND_SAVE` at the end of EVERY step!
  - Atomic Checkpoint: Writes to `CHECKPOINT_latest.pt.tmp` + fsync + `os.replace` -> never corrupts disk!
  - Exact RNG Continuity: Saves PyTorch CPU/CUDA RNG + NumPy data-loader RNG state (zero batch replay/skip!)
  - Safety Guard: Checks `nvidia-smi` power limit on startup and logs loud warning if > 265W!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from pulser_v6_model import PulserV6
import pulser_v61_fast as V61

CORPUS_DIR = Path("/home/huang/filetank/news2/v6/corpus_65k")
BLIND_PATH = CORPUS_DIR / "BLIND_V6_SUITE.pt"

# 42% Clean Chinese + 6% Clean Apache-2.0 ZH Medical + 42% Clean English/Math + 10% AST-Verified Permissive Python (30.06B pool!)
MIX_WEIGHTS = [
    ("zh_fineweb_hq_v6.bin",     0.255),
    ("zh_wiki_v6.bin",           0.110),
    ("zh_fineweb_v2_v6.bin",     0.055),
    ("zh_medical_v6.bin",        0.060),  # 1.221B clean Apache-2.0 Chinese medical
    ("en_fineweb_edu_v6.bin",    0.165),  # 5.197B EN FineWeb-Edu
    ("en_wiki_v6.bin",           0.125),  # 5.362B EN Wiki
    ("en_cosmopedia_v6.bin",     0.065),  # 1.886B EN Cosmopedia v2
    ("en_finemath_v6.bin",       0.065),  # 2.375B EN FineMath 4+
    ("code_python_v6.bin",       0.021),  # 0.468B AST-verified Python (part 1)
    ("code_python_extra_v6.bin", 0.079),  # 1.801B AST-verified Apache-2.0/MIT/BSD Python (part 2 -> exact 10.0% Python!)
]


class ResumableBilingualLoader:
    """Bit-exact resumable multi-source uint16 memmap loader."""
    def __init__(self, corpus_dir: Path, seq_len: int, bs: int, seed: int = 20261224):
        self.seq_len = seq_len
        self.bs = bs
        self.rng = np.random.default_rng(seed)
        self.mmaps = []
        probs = []
        for fname, w in MIX_WEIGHTS:
            p = corpus_dir / fname
            if p.exists() and p.stat().st_size > (seq_len + 2) * 2:
                mm = np.memmap(p, dtype=np.uint16, mode="r")
                self.mmaps.append((fname, mm, len(mm) - seq_len - 2))
                probs.append(w)
        assert self.mmaps, f"No corpus .bin files found in {corpus_dir}"
        p_arr = np.asarray(probs, dtype=np.float64)
        self.probs = p_arr / p_arr.sum()

    def total_corpus_tokens(self) -> int:
        return sum(len(mm) for _, mm, _ in self.mmaps)

    def state_dict(self) -> dict:
        return {"rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, st: dict):
        if st and "rng_state" in st:
            self.rng.bit_generator.state = st["rng_state"]

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        src_idxs = self.rng.choice(len(self.mmaps), size=self.bs, p=self.probs)
        xs = np.empty((self.bs, self.seq_len), dtype=np.int64)
        ys = np.empty((self.bs, self.seq_len), dtype=np.int64)
        for i, si in enumerate(src_idxs):
            _, mm, max_off = self.mmaps[int(si)]
            off = int(self.rng.integers(0, max_off))
            seg = mm[off : off + self.seq_len + 1].astype(np.int64)
            xs[i] = seg[:-1]
            ys[i] = seg[1:]
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


def atomic_torch_save(obj: dict, path: Path):
    """Crash-proof atomic checkpoint write: tmp -> flush -> fsync -> os.replace."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json_write(obj: dict, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_gpu_power_limit(max_expected_w: float = 265.0):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,power.limit,persistence_mode,temperature.gpu,memory.used", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip()
        print(f"[GPU_CHECK] {out}", flush=True)
        parts = [p.strip() for p in out.split(",")]
        pl_w = float(parts[1].replace("W", "").strip())
        if pl_w > max_expected_w:
            print(
                f"[WARNING] GPU power.limit is {pl_w:.1f}W (> {max_expected_w:.0f}W)! "
                f"Apply 260W cap with: sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 260",
                flush=True,
            )
        return pl_w
    except Exception as e:
        print(f"[GPU_CHECK] skipped ({e})", flush=True)
        return None


@torch.no_grad()
def eval_blind_suite(model: PulserV6, suite: dict, device: torch.device) -> dict:
    model.eval()
    res = {}

    def _eval_docs(docs: list[list[int]], bs: int = 16):
        tot_loss, tot_acc, tot_n = 0.0, 0.0, 0
        for i in range(0, len(docs), bs):
            arr = torch.tensor(docs[i : i + bs], dtype=torch.long, device=device)
            x, y = arr[:, :-1], arr[:, 1:]
            lg = model.forward_seq(x, use_bf16=True)
            tot_loss += F.cross_entropy(lg, y.reshape(-1), reduction="sum").item()
            tot_acc += (lg.argmax(dim=-1) == y.reshape(-1)).float().sum().item()
            tot_n += y.numel()
        return round(tot_loss / max(1, tot_n), 4), round(100.0 * tot_acc / max(1, tot_n), 2)

    for key in ["zh_wiki", "zh_edu", "en_edu", "en_wiki", "code_py"]:
        ce, t1 = _eval_docs(suite[key])
        res[f"{key}_ce"] = ce
        res[f"{key}_t1"] = t1

    # Composite bilingual knowledge CE (average of ZH_wiki, ZH_edu, EN_edu, EN_wiki)
    res["bilingual_ce"] = round(
        0.25 * (res["zh_wiki_ce"] + res["zh_edu_ce"] + res["en_edu_ce"] + res["en_wiki_ce"]), 4
    )

    # Cross-distractor 512-tok associative recall
    probes = suite["distractor_probes"]
    arr = torch.tensor([p[0] for p in probes], dtype=torch.long, device=device)
    x_p, y_p = arr[:, :-1], arr[:, 1:]
    lg_p = model.forward_seq(x_p, use_bf16=True).view(len(probes), -1, model.vocab)
    first_ce = F.cross_entropy(lg_p[:, :127].reshape(-1, model.vocab), y_p[:, :127].reshape(-1)).item()
    rep_lg = lg_p[:, 639:].reshape(-1, model.vocab)
    rep_y = y_p[:, 639:].reshape(-1)
    rep_ce = F.cross_entropy(rep_lg, rep_y).item()
    rep_t1 = (rep_lg.argmax(dim=-1) == rep_y).float().mean().item() * 100.0
    res["distractor_rep_ce"] = round(rep_ce, 4)
    res["distractor_gain"] = round(first_ce - rep_ce, 4)
    res["distractor_rep_t1"] = round(rep_t1, 2)

    # 31-slot MoM router utilization & entropy
    if model.n_routed > 0:
        x_diag = torch.tensor(
            [s[:384] for s in (suite["zh_edu"][:8] + suite["en_edu"][:8])],
            dtype=torch.long, device=device,
        )
        captured = []
        hooks = [bk.router.register_forward_hook(lambda _m, _i, o: captured.append(o.detach().float()))
                 for bk in model.mems if bk.router is not None]
        _ = model.forward_seq(x_diag, use_bf16=True)
        for h in hooks:
            h.remove()
        E = model.n_routed
        logE = math.log(E)
        ents, actives, maxps = [], [], []
        for rlog in captured:
            top_idx = torch.sigmoid(rlog).argmax(dim=-1).reshape(-1)
            cnt = torch.bincount(top_idx, minlength=E).float()
            p = cnt / cnt.sum().clamp_min(1.0)
            ents.append(-(p * p.clamp_min(1e-9).log()).sum().item() / logE)
            actives.append((cnt > 0).float().mean().item() * E)
            maxps.append(p.max().item())
        res["mom_active_slots"] = round(sum(actives) / len(actives), 1)
        res["mom_ent_ratio"] = round(sum(ents) / len(ents), 4)
        res["mom_max_slot_share"] = round(max(maxps), 4)

    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", type=str, default="V6mom")
    ap.add_argument("--run-dir", type=str, default="/home/huang/filetank/news2/v6/runs/pulser_v6mom_523m_wsd_20261224")
    ap.add_argument("--steps", type=int, default=305000, help="305,000 steps x 65,536 tok/step = 20.0B tokens")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--ga", type=int, default=4, help="8 x 2048 x 4 = 65,536 tok/step")
    ap.add_argument("--lr", type=float, default=5e-4, help="WSD stable plateau peak LR")
    ap.add_argument("--min-lr", type=float, default=2e-5, help="Final LR during cooldown phase")
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--cooldown-start", type=int, default=0,
                    help="0 = pure WSD stable plateau (fork cooldown anytime!); >0 = cosine decay from this step to --steps")
    ap.add_argument("--lb-weight", type=float, default=0.002)
    ap.add_argument("--hom-weight", type=float, default=0.10)
    ap.add_argument("--grad-checkpoint", choices=["mem", "full", "none"], default="mem")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--milestone-every", type=int, default=25000, help="Permanent forkable snapshot every ~1.64B tok")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--init-from", type=str, default="", help="Optional model weights to fork a cooldown run from")
    ap.add_argument("--gchk-banks", type=int, default=2, help="Number of MoM banks to grad-checkpoint (out of 9)")
    ap.add_argument("--muon-warmup", type=int, default=300, help="Muon LR warmup steps after migrating from AdamW")
    ap.add_argument("--require-power-cap", type=float, default=0.0,
                    help="If >0, refuse to start when GPU power.limit exceeds this watt ceiling")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = run_dir / "STOP_AND_SAVE"
    ckpt_latest = run_dir / "CHECKPOINT_latest.pt"
    best_path = run_dir / "MODEL_v6mom_best.pt"
    result_path = run_dir / "RESULT.json"
    pause_state_path = run_dir / "PAUSE_STATE.json"

    # Graceful signal handling (SIGTERM / SIGINT -> clean zero-loss save after current step!)
    stop_requested = {"flag": False, "reason": ""}

    def _handle_sig(signum, _frame):
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"
        print(f"\n[SIGNAL] Caught signal {signum}! Finishing current step and saving atomic checkpoint...", flush=True)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    pl_w = check_gpu_power_limit(265.0)
    if args.require_power_cap > 0 and pl_w is not None and pl_w > args.require_power_cap:
        print(f"[ABORT] GPU power limit {pl_w:.1f}W exceeds --require-power-cap {args.require_power_cap:.1f}W!", flush=True)
        sys.exit(2)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    suite = torch.load(str(BLIND_PATH), map_location="cpu", weights_only=False)
    loader = ResumableBilingualLoader(CORPUS_DIR, seq_len=args.seq_len, bs=args.bs, seed=args.seed)

    gchk_val = False if args.grad_checkpoint == "none" else args.grad_checkpoint
    model = PulserV6.from_preset(args.preset, dropout=0.05, grad_checkpoint=gchk_val).to(device)
    model.train()
    n_tot = sum(p.numel() for p in model.parameters())
    m_mb = model.m_state_bytes() / 1e6

    V61.enable_v61_fast(model, use_fp8=True, fp8_ffn_only=True, compile_ffn=True)
    V61.apply_selective_mem_gchk(model, n_gchk_banks=args.gchk_banks)
    opt = V61.MoonlightMuonAdamW(model, lr=args.lr, weight_decay=0.1, muon_momentum=0.95, betas=(0.9, 0.95))
    muon_start_step = None

    start_step = 0
    tokens_seen = 0
    best_bi_ce = 999.0
    curve = []
    elapsed_prev_sec = 0.0

    # Auto-resume from CHECKPOINT_latest.pt if present!
    if ckpt_latest.exists():
        print(f"[RESUME] Loading full atomic checkpoint from {ckpt_latest}...", flush=True)
        ck = torch.load(str(ckpt_latest), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        resumed_muon = opt.load_state_dict(ck["opt"])
        muon_start_step = None if resumed_muon else int(ck["step"])
        start_step = int(ck["step"])
        tokens_seen = int(ck["tokens_seen"])
        best_bi_ce = float(ck.get("best_bilingual_ce", 999.0))
        curve = list(ck.get("curve", []))
        elapsed_prev_sec = float(ck.get("elapsed_sec", 0.0))
        loader.load_state_dict(ck.get("loader", {}))
        if "rng_cpu" in ck:
            torch.set_rng_state(ck["rng_cpu"])
        if "rng_cuda" in ck and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(ck["rng_cuda"])
            except Exception:
                pass
        if stop_flag.exists():
            stop_flag.unlink()
        print(
            f"[RESUMED] Pulser {args.preset} at step={start_step:,}/{args.steps:,} "
            f"({tokens_seen/1e9:.4f}B tok, best_bi_ce={best_bi_ce:.4f}, prior={elapsed_prev_sec/3600:.2f}h)",
            flush=True,
        )
    elif args.init_from:
        print(f"[FORK] Initializing model weights from {args.init_from}...", flush=True)
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"] if "model" in ck else ck)

    plan = {
        "name": f"Pulser-{args.preset}",
        "preset": args.preset,
        "cfg": model.cfg_dict(),
        "trainable_params": n_tot,
        "m_state_mb": round(m_mb, 2),
        "corpus_tokens": loader.total_corpus_tokens(),
        "bs": args.bs, "seq_len": args.seq_len, "ga": args.ga,
        "tokens_per_step": args.bs * args.seq_len * args.ga,
        "target_steps": args.steps,
        "target_tokens": args.steps * args.bs * args.seq_len * args.ga,
        "lr": args.lr, "min_lr": args.min_lr, "warmup": args.warmup,
        "cooldown_start": args.cooldown_start,
        "lb_weight": args.lb_weight, "grad_checkpoint": args.grad_checkpoint,
    }
    atomic_json_write(plan, run_dir / "PLAN.json")
    print(
        f"=== Pulser V6.1mom (FP8-FFN + ZC-MoM + LMv2 + Moonlight-Muon, gchk={args.gchk_banks}/9) WSD Pretraining | params={n_tot/1e6:.2f}M | M={m_mb:.2f} MB (240x v5) | "
        f"pool={loader.total_corpus_tokens()/1e9:.2f}B tok | tok/step={args.bs*args.seq_len*args.ga:,} | "
        f"gchk={args.grad_checkpoint} ===",
        flush=True,
    )

    def get_lr(step_idx: int) -> float:
        # WSD: linear warmup -> constant plateau -> optional cosine cooldown
        if step_idx < args.warmup:
            return args.lr * (step_idx + 1) / max(1, args.warmup)
        if args.cooldown_start > 0 and step_idx >= args.cooldown_start:
            prog = min(1.0, (step_idx - args.cooldown_start) / max(1, args.steps - args.cooldown_start))
            return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        return args.lr

    t_session = time.monotonic()
    t_win = t_session
    tok_win = 0
    ce_win = 0.0
    aux_win = 0.0
    cnt_win = 0
    tok_per_step = args.bs * args.seq_len * args.ga

    def save_full_checkpoint(step_now: int, status_tag: str = "running"):
        tot_sec = elapsed_prev_sec + (time.monotonic() - t_session)
        payload = {
            "cfg": model.cfg_dict(),
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "step": step_now,
            "tokens_seen": tokens_seen,
            "best_bilingual_ce": best_bi_ce,
            "curve": curve,
            "elapsed_sec": tot_sec,
            "loader": loader.state_dict(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "args": vars(args),
        }
        atomic_torch_save(payload, ckpt_latest)
        atomic_json_write(
            {
                "status": status_tag,
                "preset": args.preset,
                "step": step_now,
                "target_steps": args.steps,
                "tokens_seen": tokens_seen,
                "tokens_seen_b": round(tokens_seen / 1e9, 4),
                "best_bilingual_ce": best_bi_ce,
                "elapsed_hours": round(tot_sec / 3600.0, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
                "latest_eval": curve[-1] if curve else None,
                "curve": curve[-200:],
            },
            result_path,
        )

    for step in range(start_step + 1, args.steps + 1):
        cur_lr = get_lr(step - 1)
        if muon_start_step is not None and args.muon_warmup > 0 and (step - muon_start_step) <= args.muon_warmup:
            frac = 0.05 + 0.95 * ((step - muon_start_step) / float(args.muon_warmup))
            cur_lr_muon = cur_lr * min(1.0, frac)
        else:
            cur_lr_muon = cur_lr
        opt.set_lr(cur_lr, cur_lr_muon)

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_aux = 0.0
        step_srs = None
        for _ in range(args.ga):
            xb, yb = loader.next_batch(device)
            ce, srs, mom_aux = model.forward_seq(xb, targets=yb, use_bf16=True, return_aux=True)
            hom = args.hom_weight * sum((sr - 0.145).square() for sr in srs) / len(srs)
            loss = (ce + hom + args.lb_weight * mom_aux) / args.ga
            loss.backward()
            step_ce += ce.item() / args.ga
            step_aux += mom_aux.item() / args.ga
            step_srs = [float(sr.detach()) for sr in srs]

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()

        tokens_seen += tok_per_step
        tok_win += tok_per_step
        ce_win += step_ce
        aux_win += step_aux
        cnt_win += 1

        if step % args.log_every == 0 or step == start_step + 1:
            dt = time.monotonic() - t_win
            tps = tok_win / max(dt, 1e-3)
            sr_min, sr_mean, sr_max = min(step_srs), sum(step_srs) / len(step_srs), max(step_srs)
            tot_h = (elapsed_prev_sec + time.monotonic() - t_session) / 3600.0
            print(
                f"  [V6mom] step {step:6d}/{args.steps} ({tokens_seen/1e9:6.4f}B) | "
                f"ce={ce_win/cnt_win:.4f} aux={aux_win/cnt_win:.3f} | lr={cur_lr:.2e} gn={gn:.2f} | "
                f"sr=[{sr_min*100:.1f}/{sr_mean*100:.1f}/{sr_max*100:.1f}%] | {tps:8,.0f} tok/s ({tps*86400/1e9:.2f}B/d) | {tot_h:.2f}h",
                flush=True,
            )
            t_win = time.monotonic()
            tok_win = 0
            ce_win = 0.0
            aux_win = 0.0
            cnt_win = 0

        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_blind_suite(model, suite, device)
            ev["step"] = step
            ev["tokens_seen"] = tokens_seen
            ev["lr"] = cur_lr
            ev["elapsed_hours"] = round((elapsed_prev_sec + time.monotonic() - t_session) / 3600.0, 3)
            curve.append(ev)
            is_best = ev["bilingual_ce"] < best_bi_ce
            if is_best:
                best_bi_ce = ev["bilingual_ce"]
                atomic_torch_save({"cfg": model.cfg_dict(), "model": model.state_dict(), "step": step, "tokens_seen": tokens_seen, "eval": ev}, best_path)
            print(
                f"  >>> EVAL @{step:6d} ({tokens_seen/1e9:.3f}B): "
                f"BI={ev['bilingual_ce']:.4f}{'*' if is_best else ' '} | "
                f"ZHw={ev['zh_wiki_ce']:.4f}({ev['zh_wiki_t1']}%) ZHe={ev['zh_edu_ce']:.4f} "
                f"ENe={ev['en_edu_ce']:.4f}({ev['en_edu_t1']}%) ENw={ev['en_wiki_ce']:.4f} Py={ev['code_py_ce']:.4f} | "
                f"DistRep={ev['distractor_rep_ce']:.4f}(+{ev['distractor_gain']:.4f},{ev['distractor_rep_t1']}%) | "
                f"MoM={ev.get('mom_active_slots',0)}/{model.n_routed} ent={ev.get('mom_ent_ratio',0):.3f}",
                flush=True,
            )

        if step % args.milestone_every == 0:
            ms_path = run_dir / f"MILESTONE_step{step}_{tokens_seen/1e9:.2f}B.pt"
            atomic_torch_save({"cfg": model.cfg_dict(), "model": model.state_dict(), "step": step, "tokens_seen": tokens_seen}, ms_path)
            print(f"  [MILESTONE] Saved permanent forkable snapshot: {ms_path.name}", flush=True)

        # Check graceful pause trigger at the end of EVERY SINGLE STEP!
        if stop_flag.exists():
            stop_requested["flag"] = True
            stop_requested["reason"] = "STOP_AND_SAVE_file"

        if stop_requested["flag"]:
            t_sv = time.monotonic()
            save_full_checkpoint(step, status_tag="paused")
            if stop_flag.exists():
                stop_flag.unlink()
            atomic_json_write(
                {
                    "status": "PAUSED_CLEAN",
                    "reason": stop_requested["reason"],
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "tokens_seen_b": round(tokens_seen / 1e9, 4),
                    "best_bilingual_ce": best_bi_ce,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "save_sec": round(time.monotonic() - t_sv, 2),
                },
                pause_state_path,
            )
            print(
                f"GRACEFUL_SHUTDOWN_SAVED step={step} tokens={tokens_seen} ({tokens_seen/1e9:.4f}B) "
                f"in {time.monotonic()-t_sv:.1f}s -> safe to power off!",
                flush=True,
            )
            return

        if step % args.ckpt_every == 0:
            save_full_checkpoint(step, status_tag="running")

    save_full_checkpoint(args.steps, status_tag="completed")
    atomic_torch_save({"cfg": model.cfg_dict(), "model": model.state_dict(), "step": args.steps, "tokens_seen": tokens_seen}, run_dir / "MODEL_v6mom_final.pt")
    print(f"=== COMPLETED Pulser {args.preset} at step={args.steps} ({tokens_seen/1e9:.3f}B tok)! ===", flush=True)


if __name__ == "__main__":
    main()
