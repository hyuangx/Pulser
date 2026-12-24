#!/usr/bin/env python3
"""Minimalist O(1) Streaming CLI for E2-MP Spiking v5 (Thinking Atom / 思考原子).

Maintains a constant 1.31 MB 4-Bank Delta-Rule fast-weight state M across turns
with ZERO KV cache and ZERO self-attention.

Usage:
  python inference_cli.py --ckpt path/to/MODEL_v5_sft_v2_best.pt [--mode direct|think|tool] [--cpu]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import torch

import train_e2mp_clean1m as T
import e2mp_v5_model as V5

EOS_ID = 0
SYS_PROMPTS = {
    "direct": (
        "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. "
        "Answer clearly and accurately.\n"
    ),
    "think": (
        "System: You are E2-MP v5, a scholarly assistant. "
        "Think step by step concisely inside <think>...</think>, then give a clear final answer.\n"
    ),
    "tool": (
        "System: You are E2-MP v5, a scholarly assistant with access to tools.\n"
        'Available tools:\n[{"name": "calculator", "description": "Evaluate an exact arithmetic expression.", '
        '"parameters": {"expression": "string"}}, {"name": "python_exec", "description": "Run a short Python snippet and return stdout.", '
        '"parameters": {"code": "string"}}]\n'
        'When a tool is needed, emit:\n<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>\n'
        "If no tool is needed or no available tool applies, answer directly without calling a tool.\n"
    ),
}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="E2-MP Spiking v5 Streaming CLI")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to v5 .pt checkpoint")
    ap.add_argument("--mode", choices=("direct", "think", "tool"), default="direct")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--rep-pen", type=float, default=1.03)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    L, _, _, _ = T.E.init_runtime()
    device, tok = L.DEV, L.TOK
    ck = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    model = V5.E2MPSpikingV5(dropout=0.0, chk=8).to(device)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.eval()

    def init_session():
        st = model.init_state(1, device)
        z = None
        for tid in [EOS_ID] + tok.encode(SYS_PROMPTS[args.mode]):
            st, z, _ = model.step_infer(st, torch.tensor([tid], device=device))
        return st, z

    st, z = init_session()
    print(f"Loaded {Path(args.ckpt).name} on {device} | mode={args.mode} | O(1) state=1.31 MB")
    print("Type English prompts. Commands: /reset, /quit\n")

    while True:
        try:
            u = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not u:
            continue
        if u in ("/quit", "/exit"):
            break
        if u == "/reset":
            st, z = init_session()
            print("[Session M state reset to zero]\n")
            continue

        for tid in tok.encode(f"User: {u}\nAssistant: "):
            st, z, _ = model.step_infer(st, torch.tensor([tid], device=device))

        out_ids: list[int] = []
        prev = ""
        print("Thinking Atom> ", end="", flush=True)
        for _ in range(args.max_new):
            lg = z[0].clone()
            if args.rep_pen > 1.0 and out_ids:
                for tid in set(out_ids[-56:]):
                    lg[tid] = lg[tid] / args.rep_pen if lg[tid] > 0 else lg[tid] * args.rep_pen
            nxt = int(lg.argmax(-1).item())
            st, z, _ = model.step_infer(st, torch.tensor([nxt], device=device))
            if nxt == EOS_ID:
                break
            out_ids.append(nxt)
            cur = tok.decode(out_ids, skip_special_tokens=True)
            delta = cur[len(prev) :]
            if delta:
                prev = cur
                print(delta, end="", flush=True)
        else:
            st, z, _ = model.step_infer(st, torch.tensor([EOS_ID], device=device))
        print("\n")


if __name__ == "__main__":
    main()
