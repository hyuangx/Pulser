#!/usr/bin/env python3
"""E2-MP Spiking v5 — Phase 3A SFT v2 Trainer (ZERO Cross-Dialogue M Bleed!).

Key architectural & data breakthroughs over SFT v1:
  1. SINGLE-DIALOGUE SAMPLES (NO cross-dialogue packing!):
     Every row in every batch is ONE complete dialogue padded to SEQ_LEN=1024 (y[pad]=-100),
     so the slow-decay 1.31 MB fast-weight M ALWAYS starts from M_0=0 per conversation!
     100% eliminates cross-domain M bleed (the #1 root cause of SFT v1 degradation!).
  2. Clean zero-poison corpus (runs/e2mp_v5_sft_v2_cache_20261223/):
     - 22% chat_scholar (whitelisted clean assistant + Thinking Atom identity + format following)
     - 17% cot_math_sci (cleaned multi-step <think> without #### truncation)
     - 18% python_code  (AST-verified runnable Python — nearly doubled!)
     - 11% tool_calling (diverse 12+ calculator/python_exec patterns + Hermes/xLAM)
     - 10% mem_native_m (3-5 turn filler + dual-fact overwrite + HotpotQA + abstention)
     - 22% base_replay  (FineWeb-Edu HQ4 + Wiki-EN 1024-tok spans -> protects 14.55B knowledge!)
  3. Calm LR 1.2e-5 -> 1.5e-6 over 5,000 steps (~2h on RTX PRO 5000, ~24 GB VRAM).
  4. Saves cleanly into independent directory runs/e2mp_v5_spiking_335m_sft_v2_20261223/.
"""

import argparse
import ast
import json
import math
import os
import random
import re
import signal
import sys
import time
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

ROOT = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent))
SFT_CACHE = ROOT / "runs/e2mp_v5_sft_v2_cache_20261223"
V5_CACHE = ROOT / "runs/e2mp_v5_corpus_cache_20261212"
OLD_V4_CORPUS = ROOT / "runs/e2mp_v4_corpus_cache_20261209/corpus_v4.pt"
OLD_BLIND_EDU = ROOT / "runs/e2mp_v4_1_knowledge_cache_20261210/blind_edu60.pt"
DEFAULT_INIT_CKPT = ROOT / "runs/e2mp_v5_spiking_335m_optC_14p5b_20261219/MODEL_v5_optC_best_edu.pt"
RUN_DIR = ROOT / "runs/e2mp_v5_spiking_335m_sft_v2_20261223"

SEED = 2026122321
BS = 8
SEQ_LEN = 1024
GRAD_ACCUM = 4          # 32 complete dialogues/spans per optimizer step!
HOM_WEIGHT = 0.10
HOM_TARGET = 0.145
DROPOUT = 0.05

TOTAL_STEPS = 5000      # 160,000 clean single dialogues (~2.0h on RTX PRO 5000)
WARMUP_STEPS = 250
LR_PEAK = 1.2e-5
LR_MIN = 1.5e-6
WD = 0.05

_STOP_REQUESTED = False


def _handle_stop(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[SFT-V2-SIGNAL] Received {signum}: finishing step & saving atomic checkpoint!", flush=True)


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


def lr_mult(step: int, total: int, warmup: int, lr_peak: float) -> float:
    if step < warmup:
        return max(0.05, (step + 1) / float(max(1, warmup)))
    prog = min(1.0, (step - warmup) / float(max(1, total - warmup)))
    lr = LR_MIN + 0.5 * (lr_peak - LR_MIN) * (1.0 + math.cos(math.pi * prog))
    return lr / lr_peak


class SingleDialoguePool:
    """Zero-bleed single-dialogue sampler: returns ONE complete conversation, padded with -100 targets."""
    def __init__(self, cache_dir: Path, name: str):
        self.name = name
        self.tokens = np.memmap(cache_dir / f"{name}_tokens.bin", dtype=np.uint16, mode="r")
        self.mask = np.memmap(cache_dir / f"{name}_mask.bin", dtype=np.uint8, mode="r")
        self.offsets = np.fromfile(cache_dir / f"{name}_offsets.bin", dtype=np.int64)
        self.n_docs = len(self.offsets) - 1
        assert self.n_docs > 0, f"Empty SFT v2 pool {name}"

    def sample_one(self, rng: random.Random, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = rng.randrange(self.n_docs)
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        ln = min(e - s, seq_len + 1)
        x = torch.zeros(seq_len, dtype=torch.long)
        y = torch.full((seq_len,), -100, dtype=torch.long)
        if ln > 1:
            t = torch.from_numpy(np.array(self.tokens[s : s + ln], dtype=np.int64))
            m = torch.from_numpy(np.array(self.mask[s : s + ln], dtype=np.int64))
            L = ln - 1
            x[:L] = t[:-1]
            yt = t[1:].clone()
            yt[m[1:] == 0] = -100
            y[:L] = yt
        return x, y


def sample_batch_v2(rng: random.Random, pools: dict[str, SingleDialoguePool], replay_mms: dict, bs: int, seq_len: int):
    """Mix: 22% chat + 17% cot + 18% python + 11% tool + 10% mem_m + 22% base_replay (12% fw_hq4 + 10% wiki)."""
    xs = torch.empty((bs, seq_len), dtype=torch.long)
    ys = torch.empty((bs, seq_len), dtype=torch.long)
    for b in range(bs):
        r = rng.random()
        if r < 0.22:
            x, y = pools["chat_scholar"].sample_one(rng, seq_len)
        elif r < 0.39:
            x, y = pools["cot_math_sci"].sample_one(rng, seq_len)
        elif r < 0.57:
            x, y = pools["python_code"].sample_one(rng, seq_len)
        elif r < 0.68:
            x, y = pools["tool_calling"].sample_one(rng, seq_len)
        elif r < 0.78:
            x, y = pools["mem_native_m"].sample_one(rng, seq_len)
        elif r < 0.90:
            seg = V5T._memmap_span(rng, replay_mms["fw_hq4"], seq_len)
            x, y = seg[:-1], seg[1:]
        else:
            seg = V5T._memmap_span(rng, replay_mms["wiki"], seq_len)
            x, y = seg[:-1], seg[1:]
        xs[b] = x
        ys[b] = y
    return xs, ys


@torch.no_grad()
def greedy_gen(model, tok, device, prompt: str, max_new: int = 120) -> str:
    model.eval()
    ids = [0] + tok.encode(prompt)
    st = model.init_state(1, device)
    z = None
    for tid in ids:
        st, z, _ = model.step_infer(st, torch.tensor([tid], device=device))
    out = []
    for _ in range(max_new):
        nxt = int(z[0].argmax(-1).item())
        if nxt == 0:
            break
        out.append(nxt)
        st, z, _ = model.step_infer(st, torch.tensor([nxt], device=device))
    return tok.decode(out, skip_special_tokens=True).strip()


@torch.no_grad()
def eval_v2_probes(model, tok, device) -> dict:
    """6-probe SFT v2 health guard: knowledge, identity, <think> math, diverse tool, Python AST, M overwrite."""
    out = {}
    # 1. Knowledge retention (Jupiter!)
    g_wk = greedy_gen(model, tok, device,
        "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. Answer clearly and accurately.\n"
        "User: Which planet is the largest in the Solar System?\nAssistant: ", max_new=50)
    out["wk_ok"] = ("jupiter" in g_wk.lower())

    # 2. Identity (no 'Alex, five-year-old'!)
    g_id = greedy_gen(model, tok, device,
        "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. Answer clearly and accurately.\n"
        "User: Hi, who are you?\nAssistant: ", max_new=60)
    out["id_ok"] = ("thinking atom" in g_id.lower() or "assistant" in g_id.lower()) and ("alex" not in g_id.lower())

    # 3. 2-step <think> math (closed + correct!)
    g_math = greedy_gen(model, tok, device,
        "System: You are E2-MP v5, a scholarly assistant. Think step by step concisely inside <think>...</think>, then give a clear final answer.\n"
        "User: A shop had 45 apples, sold 18, and bought 12 more. How many apples does it have now?\nAssistant: ", max_new=120)
    out["math_ok"] = ("<think>" in g_math and "</think>" in g_math and "39" in g_math)

    # 4. Diverse Tool (parenthesized calculator!)
    g_tool = greedy_gen(model, tok, device,
        'System: You are E2-MP v5, a scholarly assistant with access to tools.\n'
        'Available tools:\n[{"name": "calculator", "description": "Evaluate an exact arithmetic expression.", "parameters": {"expression": "string"}}, '
        '{"name": "python_exec", "description": "Run a short Python snippet and return stdout.", "parameters": {"code": "string"}}]\n'
        'When a tool is needed, emit:\n<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>\n'
        'If no tool is needed or no available tool applies, answer directly without calling a tool.\n'
        'User: Calculate (125 + 375) * 14.\nAssistant: ', max_new=90)
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", g_tool, re.DOTALL)
    tool_ok = False
    if m:
        try:
            obj = json.loads(m.group(1))
            expr = str((obj.get("arguments") or {}).get("expression", ""))
            tool_ok = (obj.get("name") == "calculator" and "125" in expr and "375" in expr and "14" in expr)
        except Exception:
            pass
    out["tool_ok"] = tool_ok

    # 5. Python AST
    g_py = greedy_gen(model, tok, device,
        "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. Answer clearly and accurately.\n"
        "User: Write a Python function is_prime(n) that returns True if n is prime and False otherwise.\nAssistant: ", max_new=140)
    cb = re.findall(r"```(?:python)?\s*\n(.*?)```", g_py, re.DOTALL | re.IGNORECASE)
    py_ok = False
    for code in (cb if cb else [g_py]):
        try:
            if "def is_prime" in code:
                ast.parse(code)
                py_ok = True
                break
        except SyntaxError:
            pass
    out["py_ok"] = py_ok

    # 6. Multi-turn M overwrite (both facts!)
    g_ov = greedy_gen(model, tok, device,
        "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. Answer clearly and accurately.\n"
        "User: Please remember my favorite city is Kyoto and my pet's name is Barnaby.\n"
        "Assistant: Got it—your favorite city is Kyoto and your pet's name is Barnaby.\n"
        "User: Update: my favorite city is now Zurich.\n"
        "Assistant: Updated! Your favorite city is now Zurich, and your pet's name is still Barnaby.\n"
        "User: What is my current favorite city and what is my pet's name?\nAssistant: ", max_new=55)
    lo = g_ov.lower()
    out["ov_ok"] = ("zurich" in lo and "barnaby" in lo and "kyoto" not in lo)
    out["samples"] = {"wk": g_wk[:110], "id": g_id[:110], "math": g_math[:140], "tool": g_tool[:140], "ov": g_ov[:110]}
    return out


def build_ckpt_payload(model, opt, sched, rng, step, curve, best_score, elapsed_sec):
    return {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "rng": rng.getstate(),
        "np_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "step": step,
        "curve": curve,
        "best_score": best_score,
        "elapsed_sec": elapsed_sec,
        "cfg": model.cfg_dict(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=str, default=str(DEFAULT_INIT_CKPT))
    ap.add_argument("--run-dir", type=str, default=str(RUN_DIR))
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=BS)
    ap.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    ap.add_argument("--lr", type=float, default=LR_PEAK)
    args = ap.parse_args()

    lr_peak = args.lr
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_sentinel = run_dir / "STOP_AND_SAVE"
    if stop_sentinel.exists():
        stop_sentinel.unlink()

    t0 = time.monotonic()
    L, _, _, _ = T.E.init_runtime()
    device, tok = L.DEV, L.TOK
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    rng = random.Random(SEED)
    np.random.seed(SEED & 0xFFFFFFFF)
    torch.manual_seed(SEED & 0xFFFFFFFF)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED & 0xFFFFFFFF)

    pools = {
        name: SingleDialoguePool(SFT_CACHE, name)
        for name in ("chat_scholar", "cot_math_sci", "python_code", "tool_calling", "mem_native_m")
    }
    replay_mms = {
        "fw_hq4": np.memmap(V5_CACHE / "fineweb_edu_hq4_v5.bin", dtype=np.uint16, mode="r"),
        "wiki": np.memmap(V5_CACHE / "wiki_en_v5.bin", dtype=np.uint16, mode="r"),
    }
    c4 = torch.load(OLD_V4_CORPUS, map_location="cpu", weights_only=False)
    blind_edu = torch.load(OLD_BLIND_EDU, map_location="cpu", weights_only=False)
    blind_mh = c4["blind_multihop"]
    common_set = c4["common_set"]

    model = V5.E2MPSpikingV5(dropout=DROPOUT, chk=8).to(device)
    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in n or "ln" in n or "norm" in n or "emb" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": WD}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr_peak, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available(),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_mult(s, args.steps, WARMUP_STEPS, lr_peak))

    start_step = 0
    curve = []
    best_score = -1e9
    prev_el = 0.0
    ckpt_resume = run_dir / "CHECKPOINT_latest.pt"

    if ckpt_resume.exists():
        ck = torch.load(ckpt_resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.setstate(ck["rng"])
        start_step = ck["step"]
        curve = ck["curve"]
        best_score = ck.get("best_score", -1e9)
        prev_el = ck.get("elapsed_sec", 0.0)
        print(f"[SFT-V2] RESUMED from step {start_step}/{args.steps}", flush=True)
    else:
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["model"] if "model" in ck0 else ck0)
        atomic_write_text(json.dumps({
            "version": "e2mp_spiking_v5_335m_sft_v2_zero_bleed",
            "init_ckpt": args.init_ckpt,
            "steps": args.steps, "bs": args.bs, "seq_len": SEQ_LEN, "grad_accum": args.grad_accum,
            "lr_peak": lr_peak, "lr_min": LR_MIN, "warmup": WARMUP_STEPS, "wd": WD,
            "single_dialogue_no_pack": True,
            "mix": {"chat_scholar": 0.22, "cot_math_sci": 0.17, "python_code": 0.18, "tool_calling": 0.11, "mem_native_m": 0.10, "base_replay": 0.22},
            "test_opened": False,
        }, indent=2), run_dir / "PLAN.json")
        print(f"[SFT-V2] START ZERO-BLEED SFT v2 from {Path(args.init_ckpt).name} | steps={args.steps} | BS={args.bs} T={SEQ_LEN} GA={args.grad_accum} | lr={lr_peak:.1e}->{LR_MIN:.1e}", flush=True)

    t_int = time.monotonic()
    last_log_step = start_step

    for step_idx in range(start_step + 1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(args.grad_accum):
            x, y = sample_batch_v2(rng, pools, replay_mms, args.bs, SEQ_LEN)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits, srs = model.forward_seq(x, use_bf16=True, return_aux=True)
            ce_loss = F.cross_entropy(logits, y.reshape(-1), ignore_index=-100)
            hom_loss = HOM_WEIGHT * sum((sr - HOM_TARGET).square() for sr in srs)
            ((ce_loss + hom_loss) / args.grad_accum).backward()
            loss_val += ce_loss.item() / args.grad_accum

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        el_sec = prev_el + (time.monotonic() - t0)

        if step_idx == start_step + 20 or (step_idx % 200 == 0 and step_idx % args.eval_every != 0):
            dt_now = time.monotonic() - t_int
            sps = (step_idx - last_log_step) / max(1e-6, dt_now)
            rem_m = (args.steps - step_idx) / max(1e-6, sps) / 60.0
            print(
                f"  V5-SFTv2 step {step_idx:4d}/{args.steps} | ce={loss_val:.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {sps:.2f} step/s | {el_sec/60:.1f}m (rem ~{rem_m:.0f}m)",
                flush=True,
            )

        if step_idx % args.eval_every == 0 or step_idx == args.steps:
            model.eval()
            e_res = V4T.eval_batched_arts(model, blind_edu, common_set, device, seg_len=384)
            sw_edu = V4T.eval_swaps_batched(model, blind_edu, device, n_use=30)
            edu_m = {**e_res, **sw_edu}
            mh_m = V4T.eval_multihop_blind(model, blind_mh, device)
            pr = eval_v2_probes(model, tok, device)
            p_pass = sum(int(bool(pr[k])) for k in ("wk_ok", "id_ok", "math_ok", "tool_ok", "py_ok", "ov_ok"))
            score = p_pass * 0.25 - edu_m["ce"] - 0.5 * mh_m["ans_ce"]
            curve.append({
                "step": step_idx, "lr": sched.get_last_lr()[0], "sft_ce": round(loss_val, 4),
                "elapsed_min": round(el_sec / 60.0, 2),
                "blind_edu60": edu_m, "blind_multihop": mh_m, "probes": pr, "probe_pass_6": p_pass, "score": round(score, 4),
            })
            print(
                f"V5-SFTv2 EVAL {step_idx:4d}/{args.steps} ({el_sec/60:.1f}m) | "
                f"eduCE={edu_m['ce']:.4f}({edu_m['top1']*100:.1f}%) swM={edu_m['swM_1']:.2f} | "
                f"mhCE={mh_m['ans_ce']:.2f}(EM={mh_m['exact_match']*100:.0f}%) | "
                f"probes={p_pass}/6 [wk={int(pr['wk_ok'])} id={int(pr['id_ok'])} math={int(pr['math_ok'])} "
                f"tool={int(pr['tool_ok'])} py={int(pr['py_ok'])} ov={int(pr['ov_ok'])}]",
                flush=True,
            )
            atomic_torch_save(
                {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": step_idx, "edu_ce": edu_m["ce"], "cfg": model.cfg_dict()},
                run_dir / "MODEL_v5_sft_v2_latest.pt",
            )
            if score > best_score:
                best_score = score
                atomic_torch_save(
                    {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": step_idx, "edu_ce": edu_m["ce"], "cfg": model.cfg_dict()},
                    run_dir / "MODEL_v5_sft_v2_best.pt",
                )
            atomic_torch_save(
                build_ckpt_payload(model, opt, sched, rng, step_idx, curve, best_score, el_sec),
                ckpt_resume,
            )
            atomic_write_text(json.dumps({
                "status": "done" if step_idx == args.steps else "running",
                "elapsed_min": round(el_sec / 60.0, 2),
                "best_score": best_score,
                "curve": curve,
            }, indent=2), run_dir / "RESULT.json")
            t_int = time.monotonic()
            last_log_step = step_idx

        if _STOP_REQUESTED or stop_sentinel.exists():
            atomic_torch_save(
                build_ckpt_payload(model, opt, sched, rng, step_idx, curve, best_score, el_sec),
                ckpt_resume,
            )
            if stop_sentinel.exists():
                stop_sentinel.unlink()
            print(f"=== SFT_V2_GRACEFUL_SHUTDOWN step={step_idx}/{args.steps} ===", flush=True)
            return

    atomic_torch_save(
        {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": args.steps, "cfg": model.cfg_dict()},
        run_dir / "MODEL_v5_sft_v2_final.pt",
    )
    print(f"=== SFT v2 COMPLETE: {run_dir}/MODEL_v5_sft_v2_best.pt & final.pt ===", flush=True)


if __name__ == "__main__":
    main()
