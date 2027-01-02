"""Pulser V6.1mom Assistant-Masked Bilingual SFT Trainer (Apache-2.0/MIT Clean Chat/Math/Code/Medical).

Masks prompt tokens (labels = -100) so cross-entropy loss trains ONLY assistant responses + <|im_end|>,
teaching clean turn boundaries, concise factual replies, and zero cross-document rambling!
"""
from __future__ import annotations
import argparse, json, math, os, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

from pulser_v6_model import PulserV6
import pulser_v61_fast as V61
from pulser_v61mom_train import atomic_torch_save, check_gpu_power_limit

TOK_JSON = Path("/home/huang/filetank/news2/v6/tokenizer_65k/tokenizer.json")
SFT_JSONL = Path("/home/huang/filetank/news2/v6/sft_refined_hybrid_v6.jsonl")


class PackedSFTDataset:
    """Packs multiple conversations into exact seq_len=2048 chunks with assistant-only loss masking."""
    def __init__(self, jsonl_path: Path, tok: Tokenizer, seq_len: int = 2048, seed: int = 20261231):
        self.seq_len = seq_len
        self.tok = tok
        self.eos_id = tok.token_to_id("<|endoftext|>")
        self.im_start = tok.token_to_id("<|im_start|>")
        self.im_end = tok.token_to_id("<|im_end|>")
        self.rng = random.Random(seed)
        self.rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line)["messages"])
        self.rng.shuffle(self.rows)
        self.pos = 0
        print(f"[SFT_DATA] Loaded {len(self.rows):,} clean bilingual SFT conversations", flush=True)

    def _encode_conv(self, msgs: list[dict]) -> tuple[list[int], list[int]]:
        ids, labels = [], []
        for m in msgs:
            role = m["role"]
            content = m["content"].strip()
            hdr = self.tok.encode(f"<|im_start|>{role}\n").ids
            body = self.tok.encode(content).ids + [self.im_end] + self.tok.encode("\n").ids
            ids.extend(hdr)
            labels.extend([-100] * len(hdr))
            ids.extend(body)
            if role == "assistant":
                # Train on assistant content + <|im_end|> (exclude trailing newline)
                labels.extend(body[:-1] + [-100])
            else:
                labels.extend([-100] * len(body))
        ids.append(self.eos_id)
        labels.append(-100)
        return ids, labels

    def next_batch(self, bs: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for _ in range(bs):
            cur_ids, cur_lbls = [], []
            while len(cur_ids) < self.seq_len + 1:
                if self.pos >= len(self.rows):
                    self.rng.shuffle(self.rows)
                    self.pos = 0
                c_ids, c_lbls = self._encode_conv(self.rows[self.pos])
                self.pos += 1
                cur_ids.extend(c_ids)
                cur_lbls.extend(c_lbls)
            xs.append(cur_ids[:self.seq_len])
            ys.append(cur_lbls[1 : self.seq_len + 1])
        return (
            torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", type=str, required=True, help="Annealed V6.1mom checkpoint")
    ap.add_argument("--run-dir", type=str, default="/home/huang/filetank/news2/v6/runs/pulser_v61mom_sft_chat_20270101")
    ap.add_argument("--steps", type=int, default=3000, help="3,000 steps x 65,536 = 196M packed SFT tokens (~3.5h)")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--ga", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr", type=float, default=3e-6)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--gchk-banks", type=int, default=2)
    args = ap.parse_args()

    check_gpu_power_limit(265.0)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(TOK_JSON))
    ds = PackedSFTDataset(SFT_JSONL, tok, seq_len=args.seq_len)

    model = PulserV6.from_preset("V6mom", dropout=0.05, grad_checkpoint="mem").to(device)
    ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
    V61.enable_v61_fast(model, use_fp8=True, fp8_ffn_only=True, compile_ffn=True)
    V61.apply_selective_mem_gchk(model, n_gchk_banks=args.gchk_banks)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    def lr_at(s: int) -> float:
        if s < args.warmup:
            return args.lr * (s + 1) / max(1, args.warmup)
        p = min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * p))

    t0 = time.perf_counter()
    for step in range(args.steps):
        lr = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        sce = 0.0
        for _ in range(args.ga):
            xb, yb = ds.next_batch(args.bs, device)
            logits, srs, mom_aux = model.forward_seq(xb, use_bf16=True, return_aux=True)
            ce = F.cross_entropy(logits, yb.reshape(-1), ignore_index=-100)
            sr_m = sum(srs) / len(srs)
            loss = (ce + 0.05 * (sr_m - 0.16) ** 2 + 0.002 * mom_aux) / args.ga
            loss.backward()
            sce += ce.item() / args.ga
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        if math.isfinite(gn) and math.isfinite(sce):
            opt.step()
        if (step + 1) % 50 == 0 or step == 0:
            dt = time.perf_counter() - t0
            tps = ((step + 1) * args.bs * args.seq_len * args.ga) / max(1e-6, dt)
            print(f"  [V6.1-SFT] step {step+1:4d}/{args.steps} | sft_ce={sce:.4f} | lr={lr:.2e} gn={gn:.2f} | {tps:,.0f} tok/s", flush=True)
        if (step + 1) % 1000 == 0 or (step + 1) == args.steps:
            out_p = run_dir / f"MODEL_v61_sft_step{step+1:04d}.pt"
            atomic_torch_save({"step": step + 1, "cfg": model.cfg_dict(), "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, out_p)
            print(f"[SFT_SAVED] -> {out_p.name}", flush=True)

if __name__ == "__main__":
    main()
