#!/usr/bin/env python3
"""Pulser V6.1mom (523.5M) Streaming CLI Inference — GPU or Pure CPU, Constant 188.74 MB O(1) MoM State!

Usage:
  python3 pulser_v61_infer.py --ckpt pulser_v61mom_523m_sft_fp16.pt
  python3 pulser_v61_infer.py --ckpt pulser_v61mom_523m_sft_fp16.pt --cpu --prompt "写一个Python二分查找函数"
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from pulser_v6_model import PulserV6


def load_v61_model(ckpt_path: Path, device: torch.device) -> PulserV6:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = PulserV6(
        vocab=cfg["vocab"],
        d_model=cfg["d_model"],
        d_ffn=cfg["d_ffn"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        k_dim=cfg["k_dim"],
        v_dim=cfg["v_dim"],
        n_shared=cfg["n_shared"],
        n_routed=cfg["n_routed"],
        top_k=cfg["top_k"],
        dropout=0.0,
    )
    sd = {k: v.float() for k, v in (ck["model"] if "model" in ck else ck).items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def stream_chat(
    model: PulserV6,
    tok: Tokenizer,
    device: torch.device,
    state,
    user_text: str,
    *,
    max_new: int = 384,
    temperature: float = 0.0,
    top_p: float = 0.9,
):
    im_end = tok.token_to_id("<|im_end|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    prompt = f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(prompt).ids

    t0 = time.perf_counter()
    lg = None
    for tid in ids:
        state, lg, _ = model.step_infer(state, torch.tensor([tid], dtype=torch.long, device=device))

    gen_ids = []
    printed = ""
    turn_closed = False
    t_gen0 = time.perf_counter()
    for _ in range(max_new):
        logits = lg[0]
        if temperature <= 0.0:
            nxt = int(logits.argmax().item())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                cs = torch.cumsum(sp, dim=-1)
                mask = (cs - sp) > top_p
                sp[mask] = 0.0
                sp /= sp.sum().clamp_min(1e-8)
                nxt = int(si[torch.multinomial(sp, 1).item()].item())
            else:
                nxt = int(torch.multinomial(probs, 1).item())
        if nxt in (im_end, eos_id):
            # Feed <|im_end|>\n into state so multi-turn memory stays cleanly aligned!
            for close_id in [im_end] + tok.encode("\n").ids:
                state, _, _ = model.step_infer(state, torch.tensor([close_id], dtype=torch.long, device=device))
            turn_closed = True
            break
        gen_ids.append(nxt)
        full_txt = tok.decode(gen_ids)
        if len(full_txt) > len(printed):
            sys.stdout.write(full_txt[len(printed):])
            sys.stdout.flush()
            printed = full_txt
        state, lg, _ = model.step_infer(state, torch.tensor([nxt], dtype=torch.long, device=device))

    if not turn_closed:
        for close_id in [im_end] + tok.encode("\n").ids:
            state, _, _ = model.step_infer(state, torch.tensor([close_id], dtype=torch.long, device=device))

    dt = max(1e-6, time.perf_counter() - t_gen0)
    sys.stdout.write(f"\n  [{len(gen_ids)} tok | {len(gen_ids)/dt:.1f} tok/s | M_state=188.74 MB O(1)]\n")
    sys.stdout.flush()
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, default=str(_HERE / "tokenizer_65k" / "tokenizer.json"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--prompt", type=str, default="")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"[Pulser V6.1mom] Loading {args.ckpt} on {device} ...", flush=True)
    tok = Tokenizer.from_file(args.tokenizer)
    model = load_v61_model(Path(args.ckpt), device)
    state = model.init_state(1, device)
    print(f"[Ready] 523.5M params | 188.74 MB constant O(1) MoM v2 state | Type /reset to clear memory, /quit to exit.\n")

    if args.prompt:
        stream_chat(model, tok, device, state, args.prompt, max_new=args.max_new, temperature=args.temp, top_p=args.top_p)
        return

    while True:
        try:
            u = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            continue
        if u in ("/quit", "/exit"):
            break
        if u == "/reset":
            state = model.init_state(1, device)
            print("[Memory Cleared] MoM v2 state reset to zero.\n")
            continue
        sys.stdout.write("Pulser V6.1 > ")
        sys.stdout.flush()
        state = stream_chat(model, tok, device, state, u, max_new=args.max_new, temperature=args.temp, top_p=args.top_p)


if __name__ == "__main__":
    main()
