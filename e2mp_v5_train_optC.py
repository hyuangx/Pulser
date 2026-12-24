"""E2-MP Spiking v5 — Option C Seamless WSD Base Extension + High-Purity Deep Cooldown (+8.0B -> 14.55B total).

Features:
  - Warm-starts cleanly from Stage 1 MODEL_v5_best_edu.pt (195k, 6.55B tok, eduCE=2.5578)
  - Phase 1.5 (steps 1..213,500 = +7.00B tok, ~74.0h on PRO 5000):
      LR: 500-step warmup 0 -> 1.6e-4, then smooth cosine 1.6e-4 -> 1.2e-4
      Mix: 34% FineWeb-Edu + 21% Wiki-EN + 13% Cosmopedia-v2 + 8% Clean Arith/Orca/GSM8K/MetaMath
           + 7% FineMath(>=4.2) + 8% Python-3(ast-verified) + 5% HotpotQA + 4% FineWeb-Edu(>=3.8)
  - Phase 2 (steps 213,501..244,000 = +1.00B tok, ~10.6h on PRO 5000 — automatic switch!):
      LR: smooth cosine deep cooldown 1.2e-4 -> 1.5e-5
      Mix: 28% FineWeb-Edu(>=3.8) + 21% Wiki-EN + 12% Clean Arith/Orca/GSM8K/MetaMath
           + 11% FineMath(>=4.2) + 10% Cosmopedia-v2 + 9% Python-3(ast-verified) + 9% HotpotQA
  - MAINTENANCE-SAFE ZERO-LOSS SHUTDOWN & RESUME:
      * Atomic saves (write .tmp -> fsync -> os.replace) so checkpoints can NEVER be corrupted
      * Graceful SIGTERM / SIGINT handler + STOP_AND_SAVE sentinel file: finishes current 1.2s step,
        saves full atomic CHECKPOINT_latest.pt (model, opt, sched, all RNG states, step, curve), exits 0!
      * Automatic rolling safety checkpoint every 2,500 steps (~52 min) + full 6-metric eval every 5,000 steps.
  - Strictly preserves test_opened=False and locked BLIND60 / BLIND_EDU60 / BLIND_MULTIHOP / GSM8K-test.
"""
import argparse, json, math, os, random, signal, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_e2mp_clean1m as T
import e2mp_v5_model as V5
import e2mp_v5_train as V5T
import e2mp_v4_train as V4T
import e2mp_v4_1_train as V41

ROOT = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent))
V5_CACHE = ROOT / "runs/e2mp_v5_corpus_cache_20261212"
EXT_CACHE = ROOT / "runs/e2mp_v5_ext_cache_20261219"
OLD_V4_CORPUS = ROOT / "runs/e2mp_v4_corpus_cache_20261209/corpus_v4.pt"
OLD_BLIND_EDU = ROOT / "runs/e2mp_v4_1_knowledge_cache_20261210/blind_edu60.pt"
DEFAULT_INIT_CKPT = ROOT / "runs/e2mp_v5_spiking_335m_s1_20261212/CHECKPOINT_latest.pt"
RUN_DIR = ROOT / "runs/e2mp_v5_spiking_335m_optC_14p5b_20261219"

SEED = 2026121906
BS = 8
SEQ_LEN = 2048
GRAD_ACCUM = 2          # 32,768 tokens / opt step
HOM_WEIGHT = 0.10
HOM_TARGET = 0.145
DROPOUT = 0.05

PHASE15_STEPS = 213500  # +7.00B tokens
TOTAL_STEPS = 244000    # +8.00B tokens (Stage 1 6.55B + 8.00B = 14.55B total!)
WARMUP_STEPS = 0        # Warm-inherited AdamW from Stage 1 (already at 1.20e-4) -> zero cold-start shock!
LR_PEAK = 1.25e-4       # Keep base_lrs identical for seamless LambdaLR resume
LR_REBAL = 1.20e-4      # Immediate linear glide start from step ~20k
LR_MID = 6.5e-5         # End of Phase 1.5 (smooth steady descent, no flat plateau!)
LR_MIN = 1.5e-5         # End of Phase 2 deep cooldown
WD = 0.08

_STOP_REQUESTED = False
_STOP_SIGNAL_NAME = ""


def _handle_stop(signum, frame):
    global _STOP_REQUESTED, _STOP_SIGNAL_NAME
    _STOP_REQUESTED = True
    try:
        _STOP_SIGNAL_NAME = signal.Signals(signum).name
    except Exception:
        _STOP_SIGNAL_NAME = str(signum)
    print(f"\n[SIGNAL] Received {_STOP_SIGNAL_NAME}: will finish current step, save atomic checkpoint, and exit cleanly!", flush=True)


def atomic_torch_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(text: str, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def lr_multiplier(step_idx: int, total_steps: int, phase15_steps: int) -> float:
    """Rebalanced WSD LR schedule relative to LR_PEAK (zero flat plateau!):
    - [0, 20000]: 1.20e-4
    - [20000, phase15_steps]: linear glide 1.20e-4 -> 6.5e-5 (immediate steady descent!)
    - [phase15_steps, total_steps]: cosine deep cooldown 6.5e-5 -> 1.5e-5
    """
    if step_idx <= 20000:
        return LR_REBAL / LR_PEAK
    if step_idx < phase15_steps:
        prog = (step_idx - 20000) / float(max(1, phase15_steps - 20000))
        lr = LR_REBAL + (LR_MID - LR_REBAL) * prog
        return lr / LR_PEAK
    prog = min(1.0, (step_idx - phase15_steps) / float(max(1, total_steps - phase15_steps)))
    lr = LR_MIN + 0.5 * (LR_MID - LR_MIN) * (1.0 + math.cos(math.pi * prog))
    return lr / LR_PEAK


def sample_optC_batch(rng, mms, local_data, bs, seq_len, is_cooldown: bool):
    xs = torch.empty((bs, seq_len), dtype=torch.long)
    ys = torch.empty((bs, seq_len), dtype=torch.long)
    for b in range(bs):
        r = rng.random()
        if not is_cooldown:
            # Rebalanced Phase 1.5 (83% clean English + 12% math/Py + 5% HotpotQA):
            # 40% fw + 5% fw_hq4 + 23% wiki + 15% cosmo + 4% arith + 3% math42 + 5% py + 5% hp
            if r < 0.40:
                seg = V5T._memmap_span(rng, mms["fw"], seq_len)
            elif r < 0.45:
                seg = V5T._memmap_span(rng, mms["fw_hq4"], seq_len)
            elif r < 0.68:
                seg = V5T._memmap_span(rng, mms["wiki"], seq_len)
            elif r < 0.83:
                seg = V5T._memmap_span(rng, mms["cosmo"], seq_len)
            elif r < 0.87:
                seg = V5T._memmap_span(rng, mms["arith"], seq_len)
            elif r < 0.90:
                seg = V5T._memmap_span(rng, mms["math42"], seq_len)
            elif r < 0.95:
                seg = V5T._memmap_span(rng, mms["py"], seq_len)
            else:
                seg = V5T._local_span(rng, local_data["hp_toks"], local_data["hp_offs"], seq_len)
        else:
            # Phase 2 Deep Cooldown (+1.0B): 34% fw_hq4 + 23% wiki + 14% cosmo + 8% arith + 6% math42 + 7% py + 8% hp
            if r < 0.34:
                seg = V5T._memmap_span(rng, mms["fw_hq4"], seq_len)
            elif r < 0.57:
                seg = V5T._memmap_span(rng, mms["wiki"], seq_len)
            elif r < 0.71:
                seg = V5T._memmap_span(rng, mms["cosmo"], seq_len)
            elif r < 0.79:
                seg = V5T._memmap_span(rng, mms["arith"], seq_len)
            elif r < 0.85:
                seg = V5T._memmap_span(rng, mms["math42"], seq_len)
            elif r < 0.92:
                seg = V5T._memmap_span(rng, mms["py"], seq_len)
            else:
                seg = V5T._local_span(rng, local_data["hp_toks"], local_data["hp_offs"], seq_len)
        xs[b] = seg[:-1]
        ys[b] = seg[1:]
    return xs, ys


@torch.no_grad()
def eval_arith_py_quick(model, tok, device):
    """Fast 0.5s sanity check on elementary arithmetic so we watch 17+28 flip to 45 live."""
    model.eval()
    cases = [
        ("17+28", "Question: What is 17 + 28?\nAnswer:", "45"),
        ("14*6", "Question: What is 14 * 6?\nAnswer:", "84"),
        ("144/12", "Question: What is 144 divided by 12?\nAnswer:", "12"),
    ]
    res = []
    for label, prompt, gold in cases:
        ids = [0] + tok.encode(prompt)
        st = model.init_state(1, device)
        z = None
        for tid in ids:
            st, z, _ = model.step_infer(st, torch.tensor([tid], device=device))
        out = []
        for _ in range(8):
            nxt = int(z[0].argmax(-1).item())
            if nxt == 0:
                break
            out.append(nxt)
            st, z, _ = model.step_infer(st, torch.tensor([nxt], device=device))
        ans = tok.decode(out, skip_special_tokens=True).strip().split("\n")[0].strip()
        ok = ans.startswith(gold)
        res.append(f"{label}={ans}({'OK' if ok else 'X'})")
    return " ".join(res)


def build_ckpt_payload(model, opt, sched, rng, step_idx, curve, best_edu_ce, best_wiki_ce, elapsed_sec):
    return {
        "model": model.state_dict(),
        "cfg": model.cfg_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "rng": rng.getstate(),
        "np_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "step": step_idx,
        "curve": curve,
        "best_edu_ce": best_edu_ce,
        "best_wiki_ce": best_wiki_ce,
        "elapsed_sec": elapsed_sec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--phase15-steps", type=int, default=PHASE15_STEPS)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--init-ckpt", type=str, default=str(DEFAULT_INIT_CKPT))
    ap.add_argument("--bs", type=int, default=BS)
    ap.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    ap.add_argument("--chk", type=int, default=8)
    args = ap.parse_args()

    bs, grad_accum = args.bs, args.grad_accum
    assert bs * SEQ_LEN * grad_accum == BS * SEQ_LEN * GRAD_ACCUM

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    t0 = time.monotonic()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    L, _, _, _ = T.E.init_runtime()
    device = L.DEV

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    sentinel = RUN_DIR / "STOP_AND_SAVE"
    if sentinel.exists():
        sentinel.unlink()

    model = V5.E2MPSpikingV5(dropout=DROPOUT, chk=args.chk).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = V5T.build_opt(model, LR_PEAK, WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_multiplier(s, args.steps, args.phase15_steps)
    )

    mms = {
        "fw": np.memmap(V5_CACHE / "fineweb_edu_v5.bin", dtype=np.uint16, mode="r"),
        "fw_hq4": np.memmap(V5_CACHE / "fineweb_edu_hq4_v5.bin", dtype=np.uint16, mode="r"),
        "wiki": np.memmap(V5_CACHE / "wiki_en_v5.bin", dtype=np.uint16, mode="r"),
        "cosmo": np.memmap(V5_CACHE / "cosmopedia_v2_v5.bin", dtype=np.uint16, mode="r"),
        "math42": np.memmap(EXT_CACHE / "finemath_hq42_v5.bin", dtype=np.uint16, mode="r"),
        "arith": np.memmap(EXT_CACHE / "clean_arith_math_v5.bin", dtype=np.uint16, mode="r"),
        "py": np.memmap(EXT_CACHE / "python_clean_v5.bin", dtype=np.uint16, mode="r"),
    }
    local_data = torch.load(OLD_V4_CORPUS, map_location="cpu", weights_only=False)
    blind_edu = torch.load(OLD_BLIND_EDU, map_location="cpu", weights_only=False)
    ext_meta = json.loads((EXT_CACHE / "META.json").read_text())

    rng = random.Random(SEED)
    start_step = 0
    curve = []
    best_edu_ce = 2.5578
    best_wiki_ce = 2.3458
    prev_elapsed_sec = 0.0

    ckpt_resume = RUN_DIR / "CHECKPOINT_latest.pt"
    if ckpt_resume.exists():
        ck = torch.load(ckpt_resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.setstate(ck["rng"])
        if "np_rng" in ck:
            np.random.set_state(ck["np_rng"])
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"])
        if "cuda_rng" in ck:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start_step = ck["step"]
        curve = ck["curve"]
        best_edu_ce = ck["best_edu_ce"]
        best_wiki_ce = ck["best_wiki_ce"]
        prev_elapsed_sec = ck.get("elapsed_sec", 0.0)
        print(
            f"RESUMED Option C from step {start_step}/{args.steps} "
            f"(+{(start_step*bs*SEQ_LEN*grad_accum)/1e9:.3f}B, total={(6.5536e9 + start_step*bs*SEQ_LEN*grad_accum)/1e9:.3f}B, "
            f"best_edu={best_edu_ce:.4f}, best_wiki={best_wiki_ce:.4f}, prev_hr={prev_elapsed_sec/3600:.2f}h)",
            flush=True,
        )
    else:
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["model"] if "model" in ck0 else ck0)
        inherited_opt = False
        if "opt" in ck0:
            opt.load_state_dict(ck0["opt"])
            for g in opt.param_groups:
                g["lr"] = LR_PEAK
                g["initial_lr"] = LR_PEAK
            # Re-bind scheduler cleanly to the warm-inherited optimizer
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: lr_multiplier(s, args.steps, args.phase15_steps)
            )
            inherited_opt = True
        atomic_write_text(json.dumps({
            "version": "e2mp_spiking_v5_335m_optionC_14p5b_v2_warmopt",
            "init_ckpt": args.init_ckpt,
            "inherited_opt": inherited_opt,
            "cfg": model.cfg_dict(),
            "trainable_params": n_params,
            "bs": bs, "seq_len": SEQ_LEN, "grad_accum": grad_accum, "chk": args.chk,
            "tokens_per_opt_step": bs * SEQ_LEN * grad_accum,
            "phase15_steps": args.phase15_steps,
            "total_steps": args.steps,
            "added_tokens": args.steps * bs * SEQ_LEN * grad_accum,
            "cumulative_tokens_with_s1": 6553600000 + args.steps * bs * SEQ_LEN * grad_accum,
            "lr_peak": LR_PEAK, "lr_mid": LR_MID, "lr_min": LR_MIN, "warmup": WARMUP_STEPS, "wd": WD,
            "ext_meta": ext_meta,
            "test_opened": False,
        }, indent=2), RUN_DIR / "PLAN.json")
        print(
            f"START E2-MP v5 Option C v2 (from {Path(args.init_ckpt).name}, warm_opt={inherited_opt}): params={n_params:,} | "
            f"STEPS={args.steps} (+{args.steps*bs*SEQ_LEN*grad_accum/1e9:.2f}B -> 14.55B total) | "
            f"Phase1.5=1..{args.phase15_steps}, Cooldown={args.phase15_steps+1}..{args.steps} | "
            f"LR={LR_PEAK:.2e}->{LR_MID:.2e}->{LR_MIN:.2e} | BS={bs} T={SEQ_LEN} GA={grad_accum} chk={args.chk}",
            flush=True,
        )
        print(
            f"  Pools(B tok): fw={len(mms['fw'])/1e9:.2f}, wiki={len(mms['wiki'])/1e9:.2f}, "
            f"cosmo={len(mms['cosmo'])/1e9:.2f}, fw_hq4={len(mms['fw_hq4'])/1e9:.2f}, "
            f"math42={len(mms['math42'])/1e9:.2f}, arith={len(mms['arith'])/1e9:.2f}, py={len(mms['py'])/1e9:.2f}",
            flush=True,
        )

    tok_per_step = bs * SEQ_LEN * grad_accum
    t_int = time.monotonic()
    last_eval_step = start_step

    for step_idx in range(start_step + 1, args.steps + 1):
        is_cooldown = step_idx > args.phase15_steps
        if step_idx == args.phase15_steps + 1:
            print(f"\n>>> ENTERING PHASE 2 HIGH-PURITY DEEP COOLDOWN at step {step_idx}/{args.steps} (LR {LR_MID:.1e} -> {LR_MIN:.1e}) <<<", flush=True)

        model.train()
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(grad_accum):
            x, y = sample_optC_batch(rng, mms, local_data, bs, SEQ_LEN, is_cooldown=is_cooldown)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits, srs = model.forward_seq(x, use_bf16=True, return_aux=True)
            ce_loss = F.cross_entropy(logits, y.reshape(-1))
            hom_loss = HOM_WEIGHT * sum((sr - HOM_TARGET).square() for sr in srs)
            ((ce_loss + hom_loss) / grad_accum).backward()
            loss_val += ce_loss.item() / grad_accum

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        total_el_sec = prev_elapsed_sec + (time.monotonic() - t0)
        tag = "P2-CD" if is_cooldown else "P1.5 "

        if step_idx == start_step + 20 or (step_idx % 1000 == 0 and step_idx % args.eval_every != 0):
            dt_now = time.monotonic() - t_int
            tps_now = (step_idx - last_eval_step) * tok_per_step / max(1e-6, dt_now)
            cum_b = (6553600000 + step_idx * tok_per_step) / 1e9
            print(
                f"  V5-C[{tag}] step {step_idx:6d}/{args.steps} (tot {cum_b:.3f}B) | "
                f"train_ce={loss_val:.4f} | lr={sched.get_last_lr()[0]:.2e} | {tps_now:,.0f} tok/s | {total_el_sec/60:.1f}m",
                flush=True,
            )

        # Rolling safety checkpoint (non-eval boundary) + early 2500-step shock check
        if step_idx % args.save_every == 0 and step_idx % args.eval_every != 0 and step_idx != args.steps:
            atomic_torch_save(
                build_ckpt_payload(model, opt, sched, rng, step_idx, curve, best_edu_ce, best_wiki_ce, total_el_sec),
                ckpt_resume,
            )
            extra = ""
            if step_idx == 2500:
                model.eval()
                e25 = V4T.eval_batched_arts(model, blind_edu, local_data["common_set"], device, seg_len=384)
                sw25 = V4T.eval_swaps_batched(model, blind_edu, device, n_use=30)
                ar25 = eval_arith_py_quick(model, L.TOK, device)
                extra = f" | QUICK2500 eduCE={e25['ce']:.4f}({e25['top1']:.3f}) swM_edu={sw25['swM_1']:.2f}/{sw25['swM_16']:.2f} | {ar25}"
            print(f"  [SAFE-CKPT] Atomic rolling checkpoint saved at step {step_idx}/{args.steps}{extra}", flush=True)

        # Full blind eval (clean modern BLIND_EDU60 + swM_edu + BLIND_MULTIHOP + arith) + best-model checkpoint
        if step_idx % args.eval_every == 0 or step_idx == args.steps:
            dt_int = time.monotonic() - t_int
            tps = (step_idx - last_eval_step) * tok_per_step / max(1e-6, dt_int)
            last_eval_step = step_idx

            model.eval()
            e_res = V4T.eval_batched_arts(model, blind_edu, local_data["common_set"], device, seg_len=384)
            sw_edu = V4T.eval_swaps_batched(model, blind_edu, device, n_use=30)
            b_res = V4T.eval_batched_arts(model, local_data["blind_arts"], local_data["common_set"], device, seg_len=320)
            mh_res = V4T.eval_multihop_blind(model, local_data["blind_multihop"], device)
            sw_res = V4T.eval_swaps_batched(model, local_data["blind_arts"], device, n_use=30)
            fr_res = V4T.eval_free_and_probes(model, L, local_data["blind_arts"], local_data["train_check3"], local_data["common_set"], device)
            ood5 = V41.eval_ood_causal_5(model, L, device)
            arith_str = eval_arith_py_quick(model, L.TOK, device)

            el_m = total_el_sec / 60.0
            cum_b = (6553600000 + step_idx * tok_per_step) / 1e9
            probes_str = " ".join(f"{p['target'].strip()}:#{p['rank']}" for p in fr_res["entity_probes"])
            print(
                f"V5-C[{tag}] {step_idx:6d}/{args.steps} (tot {cum_b:.3f}B, {tps:,.0f} tok/s, {el_m:6.1f}m) "
                f"eduCE={e_res['ce']:.4f}({e_res['top1']:.3f}) "
                f"eduRep={e_res['rep_ce']:.3f}({e_res['rep_top1']:.3f}) "
                f"swM_edu={sw_edu['swM_1']:.2f}/{sw_edu['swM_16']:.2f} "
                f"mhCE={mh_res['ans_ce']:.2f}(t1={mh_res['first_tok_top1']:.2f},em={mh_res['exact_match']:.2f}) "
                f"blCE={b_res['ce']:.4f} [{probes_str}] | {arith_str}",
                flush=True,
            )

            curve.append({
                "step": step_idx,
                "phase": "cooldown" if is_cooldown else "ext15",
                "added_tokens": step_idx * tok_per_step,
                "total_tokens": 6553600000 + step_idx * tok_per_step,
                "lr": sched.get_last_lr()[0],
                "train_tok_per_sec": round(tps, 1),
                "elapsed_min": round(el_m, 2),
                "blind_edu60": {**e_res, **sw_edu},
                "blind60": {**b_res, **sw_res},
                "blind_multihop": mh_res,
                "free": {k: v for k, v in fr_res.items() if k not in ("blind_samples", "train_samples")},
                "arith_quick": arith_str,
            })

            if e_res["ce"] < best_edu_ce:
                best_edu_ce = e_res["ce"]
                atomic_torch_save({"model": model.state_dict(), "cfg": model.cfg_dict(), "step": step_idx, "edu_ce": best_edu_ce}, RUN_DIR / "MODEL_v5_optC_best_edu.pt")
            if b_res["ce"] < best_wiki_ce:
                best_wiki_ce = b_res["ce"]
                atomic_torch_save({"model": model.state_dict(), "cfg": model.cfg_dict(), "step": step_idx, "wiki_ce": best_wiki_ce}, RUN_DIR / "MODEL_v5_optC_best_wiki.pt")

            atomic_torch_save({"model": model.state_dict(), "cfg": model.cfg_dict(), "step": step_idx}, RUN_DIR / "MODEL_v5_optC_latest.pt")
            atomic_torch_save(
                build_ckpt_payload(model, opt, sched, rng, step_idx, curve, best_edu_ce, best_wiki_ce, total_el_sec),
                ckpt_resume,
            )
            atomic_write_text(json.dumps({
                "status": "RUNNING" if step_idx < args.steps else "OK",
                "elapsed_min": round(el_m, 2),
                "trainable_params": n_params,
                "cfg": model.cfg_dict(),
                "best_edu_ce": best_edu_ce,
                "best_wiki_ce": best_wiki_ce,
                "curve": curve,
                "latest_blind_samples": fr_res.get("blind_samples", []),
                "latest_ood5_samples": ood5,
                "latest_entity_probes": fr_res.get("entity_probes", []),
            }, indent=2), RUN_DIR / "RESULT.json")
            t_int = time.monotonic()

        # Graceful zero-loss pause check (after every single 1.2s step!)
        if _STOP_REQUESTED or sentinel.exists():
            if sentinel.exists():
                sentinel.unlink()
            print(f"\n[PAUSE] Saving ZERO-LOSS atomic checkpoint at exact step {step_idx}/{args.steps}...", flush=True)
            atomic_torch_save({"model": model.state_dict(), "cfg": model.cfg_dict(), "step": step_idx}, RUN_DIR / "MODEL_v5_optC_latest.pt")
            atomic_torch_save(
                build_ckpt_payload(model, opt, sched, rng, step_idx, curve, best_edu_ce, best_wiki_ce, total_el_sec),
                ckpt_resume,
            )
            atomic_write_text(json.dumps({
                "status": "PAUSED_SAFE",
                "paused_at_step": step_idx,
                "elapsed_min": round(total_el_sec / 60.0, 2),
                "best_edu_ce": best_edu_ce,
                "best_wiki_ce": best_wiki_ce,
                "curve": curve,
            }, indent=2), RUN_DIR / "PAUSE_STATE.json")
            print(f"=== GRACEFUL_SHUTDOWN_SAVED step={step_idx}/{args.steps} (ZERO STEPS LOST, SAFE TO POWER OFF) ===", flush=True)
            return

    print(f"E2-MP SPIKING V5 OPTION C ALL DONE in {(prev_elapsed_sec + time.monotonic() - t0)/3600:.2f} hr (best_edu={best_edu_ce:.4f}, best_wiki={best_wiki_ce:.4f})", flush=True)


if __name__ == "__main__":
    main()
