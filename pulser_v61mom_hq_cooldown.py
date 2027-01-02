"""Pulser V6.1mom Forked High-Quality Data Annealing (Plan B Cooldown) Trainer.

Forks cleanly from any high-LR WSD trunk CHECKPOINT_latest.pt (preserving BOTH model weights
AND Moonlight-Muon/AdamW optimizer momentum for zero-shock transition!) into a brand-new run_dir,
leaving the original high-LR trunk 100% untouched on disk!

Plan B Golden Annealing Mix (93% high-density STEM/Textbook/Math/Code/Wiki/QA, 85% web noise cut):
  - 15.0% zh_hq_stem_edu_v6.bin       (Apache-2.0 Chinese Math/Code/AI/Tech/Edu)
  - 12.0% bilingual_qa_midtrain_v6.bin (Apache-2.0/MIT Bilingual QA + GSM8K + Huatuo + <|im_end|>)
  - 15.0% code_python_extra + code_python (AST-verified permissive Python: 12% + 3%)
  - 13.0% en_finemath_v6.bin          (High-score math derivations)
  - 12.0% en_cosmopedia_v6.bin        (High-density English textbooks)
  - 11.0% zh_wiki_v6.bin              (Chinese encyclopedia facts)
  - 10.0% en_wiki_v6.bin              (English encyclopedia facts)
  -  5.0% zh_medical_v6.bin           (Apache-2.0 Chinese medical)
  -  7.0% zh_fineweb_hq (4%) + en_fineweb_edu (3%)  (small diversity anchor)
"""
from __future__ import annotations
import argparse, json, math, os, signal, sys, time
from pathlib import Path
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

from pulser_v6_model import PulserV6
import pulser_v61_fast as V61
from pulser_v61mom_train import (
    CORPUS_DIR, BLIND_PATH, atomic_torch_save, atomic_json_write,
    check_gpu_power_limit, eval_blind_suite,
)

PLANB_HQ_MIX = [
    ("zh_hq_stem_edu_v6.bin",        0.150),
    ("bilingual_qa_midtrain_v6.bin", 0.120),
    ("code_python_extra_v6.bin",     0.120),
    ("code_python_v6.bin",           0.030),
    ("en_finemath_v6.bin",           0.130),
    ("en_cosmopedia_v6.bin",         0.120),
    ("zh_wiki_v6.bin",               0.110),
    ("en_wiki_v6.bin",               0.100),
    ("zh_medical_v6.bin",            0.050),
    ("zh_fineweb_hq_v6.bin",         0.040),
    ("en_fineweb_edu_v6.bin",        0.030),
]


class PlanBAnnealingLoader:
    def __init__(self, corpus_dir: Path, seq_len: int, bs: int, seed: int = 20261231):
        self.seq_len, self.bs = seq_len, bs
        self.rng = np.random.default_rng(seed)
        self.mmaps, probs = [], []
        for fname, w in PLANB_HQ_MIX:
            p = corpus_dir / fname
            if p.exists() and p.stat().st_size > (seq_len + 2) * 2:
                mm = np.memmap(p, dtype=np.uint16, mode="r")
                self.mmaps.append((fname, mm, len(mm) - seq_len - 2))
                probs.append(w)
            else:
                print(f"[WARN_MISSING_SHARD] {fname} not found in {corpus_dir}!", flush=True)
        assert self.mmaps, f"No shards found in {corpus_dir}"
        p_arr = np.asarray(probs, dtype=np.float64)
        self.probs = p_arr / p_arr.sum()
        print("[PLAN-B MIX] Active annealing weights:", flush=True)
        for (fn, mm, _), pr in zip(self.mmaps, self.probs):
            print(f"  - {fn:30s}: {pr*100:5.1f}% ({len(mm)/1e9:.3f}B tok)", flush=True)

    def total_corpus_tokens(self) -> int:
        return sum(len(mm) for _, mm, _ in self.mmaps)

    def state_dict(self) -> dict:
        return {"rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, st: dict):
        if st and "rng_state" in st:
            self.rng.bit_generator.state = st["rng_state"]

    def next_batch(self, device: torch.device):
        src_idxs = self.rng.choice(len(self.mmaps), size=self.bs, p=self.probs)
        xs = np.empty((self.bs, self.seq_len), dtype=np.int64)
        ys = np.empty((self.bs, self.seq_len), dtype=np.int64)
        for i, si in enumerate(src_idxs):
            _, mm, mx = self.mmaps[int(si)]
            off = int(self.rng.integers(0, mx))
            seg = mm[off : off + self.seq_len + 1].astype(np.int64)
            xs[i], ys[i] = seg[:-1], seg[1:]
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fork-from", type=str, required=True, help="Trunk CHECKPOINT_latest.pt (model + Muon opt)")
    ap.add_argument("--run-dir", type=str, default="/home/huang/filetank/news2/v6/runs/pulser_v61mom_planb_cooldown_20261231")
    ap.add_argument("--steps", type=int, default=25000, help="25,000 steps x 65,536 = 1.64B high-density annealing tokens")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--start-lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--lb-weight", type=float, default=0.002)
    ap.add_argument("--hom-weight", type=float, default=0.10)
    ap.add_argument("--gchk-banks", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--require-power-cap", type=float, default=265.0)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_latest = run_dir / "CHECKPOINT_latest.pt"
    best_model = run_dir / "MODEL_v61_cooldown_best.pt"
    stop_flag = run_dir / "STOP_AND_SAVE"
    pid_file = run_dir / "TRAIN.pid"
    pid_file.write_text(str(os.getpid()))

    stop_requested = {"flag": False}
    def _sig(_s, _f):
        stop_requested["flag"] = True
        print("\n[STOP_SIGNAL] Finishing current step and saving atomic checkpoint...", flush=True)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    pl_w = check_gpu_power_limit(265.0)
    if args.require_power_cap > 0 and pl_w is not None and pl_w > args.require_power_cap:
        print(f"[ABORT] Power limit {pl_w:.1f}W > {args.require_power_cap:.1f}W!", flush=True)
        sys.exit(2)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    suite = torch.load(str(BLIND_PATH), map_location="cpu", weights_only=False)
    loader = PlanBAnnealingLoader(CORPUS_DIR, seq_len=args.seq_len, bs=args.bs, seed=args.seed)

    model = PulserV6.from_preset("V6mom", dropout=0.03, grad_checkpoint="mem").to(device)
    model.train()
    V61.enable_v61_fast(model, use_fp8=True, fp8_ffn_only=True, compile_ffn=True)
    V61.apply_selective_mem_gchk(model, n_gchk_banks=args.gchk_banks)
    opt = V61.MoonlightMuonAdamW(model, lr=args.start_lr, weight_decay=0.1, muon_momentum=0.95, betas=(0.9, 0.95))

    start_step = 0
    prior_tokens = 0
    tokens_seen = 0
    best_bi = 999.0

    if ckpt_latest.exists():
        print(f"[RESUME] Loading cooldown checkpoint {ckpt_latest}...", flush=True)
        ck = torch.load(str(ckpt_latest), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        loader.load_state_dict(ck.get("loader", {}))
        start_step = int(ck["step"])
        prior_tokens = int(ck.get("prior_tokens", 0))
        tokens_seen = int(ck["tokens_seen"])
        best_bi = float(ck.get("best_bi", 999.0))
        print(f"[RESUMED] cooldown step={start_step}/{args.steps} | total_tok={(prior_tokens+tokens_seen)/1e9:.3f}B | best_bi={best_bi:.4f}", flush=True)
    else:
        print(f"[FORK_COOLDOWN] Loading model + Muon optimizer from trunk {args.fork_from}...", flush=True)
        ck = torch.load(args.fork_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            print("[FORK_COOLDOWN] Inherited exact Moonlight-Muon + AdamW momentum (zero-shock fork!).", flush=True)
        prior_tokens = int(ck.get("tokens_seen", 0))
        best_bi = float(ck.get("best_bilingual_ce", 999.0))
        print(f"[FORK_COOLDOWN] Trunk step={ck.get('step')} ({prior_tokens/1e9:.3f}B tok, prior best_bi={best_bi:.4f}) -> decaying LR {args.start_lr:.1e} -> {args.min_lr:.1e} over {args.steps:,} steps!", flush=True)

    def get_lr(step_idx: int) -> float:
        prog = min(1.0, step_idx / max(1, args.steps))
        return args.min_lr + 0.5 * (args.start_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def save_ckpt(step_done: int, tag: str):
        t_sv = time.perf_counter()
        atomic_torch_save({
            "step": step_done, "prior_tokens": prior_tokens, "tokens_seen": tokens_seen,
            "best_bi": best_bi, "cfg": model.cfg_dict(),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "opt": opt.state_dict(), "loader": loader.state_dict(),
            "tag": tag,
        }, ckpt_latest)
        print(f"[CKPT_SAVED] cd_step={step_done:,}/{args.steps:,} ({tag}) in {time.perf_counter()-t_sv:.1f}s", flush=True)

    tok_per_step = args.bs * args.seq_len * args.ga
    t_win = time.perf_counter()
    tok_win, ce_win, aux_win, cnt_win = 0, 0.0, 0.0, 0

    for step in range(start_step, args.steps):
        cur_lr = get_lr(step)
        opt.set_lr(cur_lr, cur_lr)
        opt.zero_grad(set_to_none=True)
        sce, saux = 0.0, 0.0
        for _ in range(args.ga):
            xb, yb = loader.next_batch(device)
            ce, srs, mom_aux = model.forward_seq(xb, targets=yb, use_bf16=True, return_aux=True)
            sr_m = sum(srs) / len(srs)
            loss = (ce + args.hom_weight * (sr_m - 0.16) ** 2 + args.lb_weight * mom_aux) / args.ga
            loss.backward()
            sce += ce.item() / args.ga
            saux += mom_aux.item() / args.ga

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        if math.isfinite(gn) and math.isfinite(sce):
            opt.step()
        else:
            print(f"[WARN_NONFINITE] cd_step={step+1} ce={sce} gn={gn}", flush=True)
            opt.zero_grad(set_to_none=True)
            continue

        step_done = step + 1
        tokens_seen += tok_per_step
        tok_win += tok_per_step; ce_win += sce; aux_win += saux; cnt_win += 1

        if step_done % args.log_every == 0 or step_done == 1:
            torch.cuda.synchronize()
            dt = max(1e-6, time.perf_counter() - t_win)
            tps = tok_win / dt
            tot_b = (prior_tokens + tokens_seen) / 1e9
            print(
                f"  [V6.1-CD] step {step_done:5d}/{args.steps} (tot={tot_b:.4f}B) | ce={ce_win/cnt_win:.4f} aux={aux_win/cnt_win:.3f} | "
                f"lr={cur_lr:.2e} gn={gn:.2f} | {tps:8,.0f} tok/s ({tps*86400/1e9:.2f}B/d)",
                flush=True,
            )
            t_win = time.perf_counter()
            tok_win, ce_win, aux_win, cnt_win = 0, 0.0, 0.0, 0

        if step_done % args.eval_every == 0 or step_done == args.steps:
            ev = eval_blind_suite(model, suite, device)
            is_best = ev["bilingual_ce"] < best_bi
            if is_best:
                best_bi = ev["bilingual_ce"]
                atomic_torch_save({
                    "step": step_done, "total_tokens": prior_tokens + tokens_seen,
                    "cfg": model.cfg_dict(), "eval": ev,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                }, best_model)
            tot_b = (prior_tokens + tokens_seen) / 1e9
            print(
                f"  >>> CD_EVAL @{step_done:5d} (tot={tot_b:.3f}B): BI={ev['bilingual_ce']:.4f}{'*' if is_best else ' '} | "
                f"ZHw={ev['zh_wiki_ce']:.4f}({ev['zh_wiki_t1']}%) ZHe={ev['zh_edu_ce']:.4f} "
                f"ENe={ev['en_edu_ce']:.4f}({ev['en_edu_t1']}%) ENw={ev['en_wiki_ce']:.4f} Py={ev['code_py_ce']:.4f} | "
                f"DistRep={ev['distractor_rep_ce']:.4f}({ev['distractor_rep_t1']}%) | "
                f"MoM={ev.get('mom_active_slots',0)}/31 ent={ev.get('mom_ent_ratio',0):.3f}",
                flush=True,
            )
            t_win = time.perf_counter()

        if step_done % args.ckpt_every == 0:
            save_ckpt(step_done, "periodic")
            t_win = time.perf_counter()

        if stop_requested["flag"] or stop_flag.exists():
            if stop_flag.exists():
                stop_flag.unlink(missing_ok=True)
            save_ckpt(step_done, "paused_clean")
            print(f"[SAFE_TO_SHUTDOWN] Cooldown paused at step {step_done}.", flush=True)
            return

    save_ckpt(args.steps, "completed")
    print(f"[COOLDOWN_COMPLETED] Final best_bi={best_bi:.4f} -> {best_model}", flush=True)


if __name__ == "__main__":
    main()
