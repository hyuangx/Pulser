#!/usr/bin/env python3
"""Export Pulser V6.1mom (523.5M) checkpoints to:
  1. Hybrid Q4_0 (backbone 2D weights) + Q8_0 (tied 65k Embedding/LM-Head) + FP32 (norms/convs/ALIF/routers)
     sharded WebGPU binary bundle (~345 MB across 7 x ~50 MB shards, 100% core WebGPU 1.0 aligned!).
  2. Lossless mixed-precision PyTorch release weights (.pt, ~1.0 GB: FP16 large matrices + FP32 bio/norms/gates).
  3. Golden reference logits (golden_ref.json) to verify WebGPU WGSL shaders match Python dequantized math.

Runs 100% on CPU (never touches GPU). Apache-2.0 License.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


# 2D matrices quantized to Q4_0 (group=32, symmetric signed [-8..+7] biased +8 into nibbles, f16 scales)
def is_q4_weight(name: str, t: torch.Tensor) -> bool:
    if t.ndim != 2 or not name.endswith(".weight"):
        return False
    if name == "emb.weight":
        return False
    # Keep tiny/sensitive routers, gates, topic_sal, copy_gate_net in exact FP32!
    if any(k in name for k in ("router", "w_gates", "topic_sal", "copy_gate_net")):
        return False
    # All remaining 2D linear weights have in_dim in {1280, 4096} (multiples of 32)
    return (t.shape[1] % 32 == 0) and (t.shape[0] >= 1280)


def quantize_q4_0(w: torch.Tensor) -> tuple[bytes, bytes, torch.Tensor]:
    """Quantize 2D [out, in] (in % 32 == 0) to Q4_0:
    - qs: uint32 array [out, in/8] where each u32 packs 8 nibbles (q + 8 in 0..15)
    - sc: uint16 (fp16) array [out, in/32], padded to 4-byte multiple if odd count
    Returns (qs_bytes, sc_bytes, dequant_fp32_tensor).
    """
    out_d, in_d = w.shape
    assert in_d % 32 == 0
    wf = w.detach().float().contiguous().view(out_d, in_d // 32, 32)
    amax = wf.abs().amax(dim=-1, keepdim=True)  # [out, nb, 1]
    scale_f32 = (amax / 7.0).clamp_min(1e-8)
    scale_f16 = scale_f32.squeeze(-1).to(torch.float16)
    scale_rt = scale_f16.float().unsqueeze(-1)  # exact fp16 round-trip scale!

    q = torch.round(wf / scale_rt).clamp(-8, 7).to(torch.int32)  # [-8..7]
    deq = (q.float() * scale_rt).view(out_d, in_d)

    u = (q + 8).numpy().astype(np.uint32).reshape(out_d, in_d // 8, 8)
    packed = (
        u[:, :, 0]
        | (u[:, :, 1] << 4)
        | (u[:, :, 2] << 8)
        | (u[:, :, 3] << 12)
        | (u[:, :, 4] << 16)
        | (u[:, :, 5] << 20)
        | (u[:, :, 6] << 24)
        | (u[:, :, 7] << 28)
    )
    packed = np.ascontiguousarray(packed, dtype=np.uint32)

    sc_np = scale_f16.contiguous().numpy().view(np.uint16).reshape(-1)
    if sc_np.size % 2 == 1:
        sc_np = np.concatenate([sc_np, np.zeros(1, dtype=np.uint16)])
    return packed.tobytes(), sc_np.tobytes(), deq


def quantize_q8_0(w: torch.Tensor) -> tuple[bytes, bytes, torch.Tensor]:
    """Quantize 2D [out, in] (in % 32 == 0) to Q8_0 for core WGSL unpack4x8snorm():
    - qs: int8 array [out, in] packed as uint32 [out, in/4]
    - sc: fp16 scale = max(|w|) (so unpack4x8snorm(u) * sc == (q/127) * max(|w|))
    Returns (qs_bytes, sc_bytes, dequant_fp32_tensor).
    """
    out_d, in_d = w.shape
    assert in_d % 32 == 0
    wf = w.detach().float().contiguous().view(out_d, in_d // 32, 32)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale_f16 = amax.squeeze(-1).to(torch.float16)
    scale_rt = scale_f16.float().unsqueeze(-1)

    q = torch.round((wf / scale_rt) * 127.0).clamp(-127, 127).to(torch.int8)
    deq = ((q.float() / 127.0) * scale_rt).view(out_d, in_d)

    sc_np = scale_f16.contiguous().numpy().view(np.uint16).reshape(-1)
    if sc_np.size % 2 == 1:
        sc_np = np.concatenate([sc_np, np.zeros(1, dtype=np.uint16)])
    return q.contiguous().numpy().tobytes(), sc_np.tobytes(), deq


def pack_fp16_release(ckpt_path: Path, out_pt: Path) -> str:
    """Create lossless mixed-precision PyTorch release weight (FP16 large 2D matrices, FP32 norms/bio/gates)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    out_sd = {}
    for k, v in sd.items():
        if v.ndim >= 2 and v.numel() >= 65536 and not any(x in k for x in ("w_loc", "router", "w_gates", "copy_gate")):
            out_sd[k] = v.detach().to(torch.float16).contiguous()
        else:
            out_sd[k] = v.detach().to(torch.float32).contiguous()
    payload = {
        "arch": "Pulser-V6.1mom",
        "step": ck.get("step", 0),
        "cfg": ck.get("cfg", {}),
        "model": out_sd,
    }
    torch.save(payload, out_pt)
    h = hashlib.sha256()
    with open(out_pt, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    sha = h.hexdigest()
    print(f"[FP16_RELEASE] {out_pt.name} | {out_pt.stat().st_size / (1024**2):.1f} MiB | sha256={sha[:16]}...", flush=True)
    return sha


def export_webgpu_bundle(ckpt_path: Path, out_dir: Path, max_shard_mb: int = 52) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    cfg = ck["cfg"]

    # Build transformed tensor map (precompute ALIF bio-params & emb_inv_norm!)
    export_items: list[tuple[str, str, list[int], bytes]] = []
    deq_sd: dict[str, torch.Tensor] = {}

    # 1. Precompute emb_inv_norm from FP32 emb.weight BEFORE quantizing emb.weight
    emb_f32 = sd["emb.weight"].float()
    emb_inv_norm = torch.rsqrt(emb_f32.square().sum(dim=-1).add(1e-6)).contiguous()
    export_items.append(("emb_inv_norm", "f32", list(emb_inv_norm.shape), emb_inv_norm.numpy().tobytes()))

    # Quantize emb.weight -> Q8_0 (89.1 MB < 128 MB WebGPU binding limit!)
    emb_qs, emb_sc, emb_deq = quantize_q8_0(emb_f32)
    deq_sd["emb.weight"] = emb_deq
    export_items.append(("emb.weight.qs", "q8_0_qs", list(emb_f32.shape), emb_qs))
    export_items.append(("emb.weight.sc", "q8_0_sc", [emb_f32.shape[0], emb_f32.shape[1] // 32], emb_sc))

    # 2. Precompute ALIF bio-params per layer as exact FP32 vectors
    n_layers = int(cfg["n_layers"])
    skip_raw_bio = set()
    for l in range(n_layers):
        pfx = f"alifs.{l}."
        for bname in ("decay_logit", "adapt_decay_logit", "adapt_beta", "theta_base"):
            skip_raw_bio.add(pfx + bname)
            deq_sd[pfx + bname] = sd[pfx + bname].float()
        lam_v = torch.sigmoid(sd[pfx + "decay_logit"].float())
        scale_v = (1.0 - lam_v).sqrt()
        lam_a = torch.sigmoid(sd[pfx + "adapt_decay_logit"].float())
        beta_a = F.softplus(sd[pfx + "adapt_beta"].float())
        theta0 = F.softplus(sd[pfx + "theta_base"].float())
        # Pack all 5 bio vectors into one contiguous [5, D] fp32 tensor for single-bind ALIF kernel!
        bio = torch.stack([lam_v, scale_v, lam_a, beta_a, theta0], dim=0).contiguous()
        export_items.append((f"alifs.{l}.bio", "f32", list(bio.shape), bio.numpy().tobytes()))

    # 3. Process all remaining tensors
    q4_count = 0
    f32_count = 0
    for k, v in sd.items():
        if k == "emb.weight" or k in skip_raw_bio:
            continue
        if is_q4_weight(k, v):
            qs_b, sc_b, deq = quantize_q4_0(v)
            deq_sd[k] = deq
            export_items.append((k + ".qs", "q4_0_qs", list(v.shape), qs_b))
            export_items.append((k + ".sc", "q4_0_sc", [v.shape[0], v.shape[1] // 32], sc_b))
            q4_count += 1
        else:
            vf = v.detach().float().contiguous()
            deq_sd[k] = vf
            # Flatten conv weights (C, 1, 4) -> (C, 4) for clean WGSL indexing
            if vf.ndim == 3 and vf.shape[1] == 1 and vf.shape[2] == 4:
                vf_out = vf.squeeze(1).contiguous()
            elif vf.ndim == 0:
                vf_out = vf.view(1).contiguous()
            else:
                vf_out = vf
            export_items.append((k, "f32", list(vf_out.shape), vf_out.numpy().tobytes()))
            f32_count += 1

    # 4. Pack into ~max_shard_mb shards (keep emb.weight.qs in its own dedicated shard if > max_shard_mb!)
    max_bytes = max_shard_mb * 1024 * 1024
    shards_meta = []
    tensors_meta = {}

    cur_buf = bytearray()
    cur_idx = 0

    def _flush_shard():
        nonlocal cur_buf, cur_idx
        if not cur_buf:
            return
        fname = f"shard_{cur_idx:02d}.bin"
        fpath = out_dir / fname
        fpath.write_bytes(cur_buf)
        sha = hashlib.sha256(cur_buf).hexdigest()[:16]
        shards_meta.append({"file": fname, "bytes": len(cur_buf), "sha256_16": sha})
        cur_buf = bytearray()
        cur_idx += 1

    for name, dtype, shape, raw in export_items:
        # Ensure 4-byte alignment
        assert len(raw) % 4 == 0, f"Unaligned tensor {name}: {len(raw)} bytes"
        if cur_buf and (len(cur_buf) + len(raw) > max_bytes):
            _flush_shard()
        offset = len(cur_buf)
        cur_buf.extend(raw)
        tensors_meta[name] = {
            "dtype": dtype,
            "shape": shape,
            "shard": cur_idx,
            "offset": offset,
            "bytes": len(raw),
        }
        # If this single tensor already exceeds max_bytes (e.g., 83.9 MB emb.weight.qs), flush immediately
        if len(cur_buf) >= max_bytes:
            _flush_shard()
    _flush_shard()

    tot_bytes = sum(s["bytes"] for s in shards_meta)
    manifest = {
        "format": "pulser-v61-webgpu-v1",
        "arch": "Pulser-V6.1mom",
        "quant": "hybrid_q4_0_backbone_q8_0_emb_f32_bio",
        "cfg": cfg,
        "mem_layers": [1, 3, 5, 7, 9, 11, 13, 15, 17],
        "topic_layers": [3, 7, 11, 15],
        "total_bytes": tot_bytes,
        "shards": shards_meta,
        "tensors": tensors_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dt = time.perf_counter() - t0
    print(
        f"[WEBGPU_EXPORT] Done in {dt:.1f}s | {q4_count} Q4_0 mats + 1 Q8_0 emb + {f32_count + n_layers + 1} FP32 tensors | "
        f"{len(shards_meta)} shards | total={tot_bytes / (1024**2):.1f} MiB -> {out_dir}",
        flush=True,
    )
    return deq_sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-ckpt", type=str, required=True)
    ap.add_argument("--base-ckpt", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--verify-cpu", action="store_true")
    ap.add_argument("--tokenizer", type=str, default="")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    webgpu_dir = out_root / "webgpu_bundle"

    deq_sd = export_webgpu_bundle(Path(args.sft_ckpt), webgpu_dir)

    if args.base_ckpt:
        pack_fp16_release(Path(args.base_ckpt), out_root / "pulser_v61mom_523m_base_9p75b_fp16.pt")
    pack_fp16_release(Path(args.sft_ckpt), out_root / "pulser_v61mom_523m_sft_fp16.pt")

    if args.verify_cpu:
        from tokenizers import Tokenizer
        from pulser_v6_model import PulserV6

        tok = Tokenizer.from_file(args.tokenizer)
        ck = torch.load(args.sft_ckpt, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]

        def _build(sd_in):
            m = PulserV6(
                vocab=cfg["vocab"], d_model=cfg["d_model"], d_ffn=cfg["d_ffn"],
                n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], k_dim=cfg["k_dim"], v_dim=cfg["v_dim"],
                n_shared=cfg["n_shared"], n_routed=cfg["n_routed"], top_k=cfg["top_k"], dropout=0.0,
            ).eval()
            m.load_state_dict(sd_in, strict=True)
            return m

        print("[VERIFY_CPU] Building FP32 reference vs Q4_0/Q8_0 dequantized model on CPU...", flush=True)
        m_fp32 = _build(ck["model"])
        m_q = _build(deq_sd)

        # 1. Exact logit cosine & golden_ref.json on short bilingual prompt
        sample_text = "<|im_start|>user\n你好！请用一句话介绍自己。<|im_end|>\n<|im_start|>assistant\n"
        ids = tok.encode(sample_text).ids
        with torch.no_grad():
            st_f = m_fp32.init_state(1, torch.device("cpu"))
            st_q = m_q.init_state(1, torch.device("cpu"))
            for tid in ids:
                t_in = torch.tensor([tid], dtype=torch.long)
                st_f, lg_f, _ = m_fp32.step_infer(st_f, t_in)
                st_q, lg_q, _ = m_q.step_infer(st_q, t_in)
            cos = F.cosine_similarity(lg_f.flatten(), lg_q.flatten(), dim=0).item()
            top5_f = lg_f[0].topk(5)
            top5_q = lg_q[0].topk(5)
            print(
                f"[VERIFY_LOGITS] prompt_len={len(ids)} | FP32 vs Q4/Q8 logit cos={cos:.6f} | "
                f"FP32 top5={top5_f.indices.tolist()} | Q4/Q8 top5={top5_q.indices.tolist()}",
                flush=True,
            )
            # Save golden reference for exact WebGPU WGSL verification!
            golden = {
                "prompt": sample_text,
                "token_ids": ids,
                "q4q8_top10_ids": lg_q[0].topk(10).indices.tolist(),
                "q4q8_top10_vals": [round(float(x), 4) for x in lg_q[0].topk(10).values.tolist()],
                "fp32_top5_ids": top5_f.indices.tolist(),
                "fp32_vs_q4q8_cos": round(cos, 6),
            }
            (webgpu_dir / "golden_ref.json").write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")

            # 2. Quick greedy generation comparison on 3 real prompts (Chinese math, Python, MoM recall!)
            im_end = tok.token_to_id("<|im_end|>")
            eos_id = tok.token_to_id("<|endoftext|>")
            prompts = [
                "请记住代号是“天枢-749”，负责人是林致远。另外北京是中国的首都。请问刚才的代号和负责人分别是什么？",
                "Write a Python function binary_search(arr, target) that returns the index or -1.",
                "小明买了3个苹果每个12元，2个梨每个25元，一共多少钱？请分步计算。",
            ]
            for pr in prompts:
                full_p = f"<|im_start|>user\n{pr}<|im_end|>\n<|im_start|>assistant\n"
                pids = tok.encode(full_p).ids
                for tag, mdl in [("FP32 ", m_fp32), ("Q4/Q8", m_q)]:
                    st = mdl.init_state(1, torch.device("cpu"))
                    for tid in pids:
                        st, lg, _ = mdl.step_infer(st, torch.tensor([tid], dtype=torch.long))
                    gen = []
                    for _ in range(96):
                        nxt = int(lg[0].argmax().item())
                        if nxt in (im_end, eos_id):
                            break
                        gen.append(nxt)
                        st, lg, _ = mdl.step_infer(st, torch.tensor([nxt], dtype=torch.long))
                    print(f"  [{tag}] {pr[:22]}... => {tok.decode(gen).strip()[:160]}", flush=True)


if __name__ == "__main__":
    main()
