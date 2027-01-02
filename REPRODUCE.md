# Pulser V6.1mom (`v0.6.1`) Reproduction & Quickstart Guide

**[English](REPRODUCE.md) | [中文复现指南](REPRODUCE_zh.md) | [README](README.md) | [Architecture & Math](ARCHITECTURE.md)**

---

## 1. Prerequisites

- **Browser WebGPU Demo**: Zero install! Any WebGPU-capable browser (Chrome 113+ / Edge 113+ / Safari 26+).
- **Python Inference & Training**: Python `3.10–3.12`, `PyTorch >= 2.6` (training tested on `PyTorch 2.11+cu130` & `Triton 3.6`; CPU-only inference needs no CUDA).

```bash
pip install -r requirements.txt
```

---

## 2. Path A: Instant Streaming Chat (GPU or Pure `--cpu`)

Download the lossless mixed-precision chat weights (`1003.4 MiB`, Apache-2.0) from **[GitHub Releases `v0.6.1`](https://github.com/hyuangx/Pulser/releases/tag/v0.6.1)**:

```bash
curl -L -o pulser_v61mom_523m_sft_fp16.pt \
  https://github.com/hyuangx/Pulser/releases/download/v0.6.1/pulser_v61mom_523m_sft_fp16.pt

# Interactive streaming CLI (uses CUDA if available, or add --cpu)
python3 pulser_v61_infer.py --ckpt pulser_v61mom_523m_sft_fp16.pt

# Single-prompt test
python3 pulser_v61_infer.py --ckpt pulser_v61mom_523m_sft_fp16.pt \
  --prompt "Write a Python function binary_search(arr, target) that returns the index or -1."
```

---

## 3. Path B: Export Hybrid Q4/Q8 WebGPU Bundle & Run Locally

```bash
# 1. Pure-CPU export to 329.3 MiB Hybrid Q4_0/Q8_0/FP32 shards (~4s)
#    Add --verify-cpu to verify FP32 vs Q4/Q8 cosine similarity & emit golden_ref.json
python3 export_v61_webgpu.py \
  --sft-ckpt pulser_v61mom_523m_sft_fp16.pt \
  --out-dir ./release_v061 \
  --verify-cpu \
  --tokenizer tokenizer_65k/tokenizer.json

# 2. Link bundle into docs/webgpu/weights (gitignored)
cp tokenizer_65k/tokenizer.json ./release_v061/webgpu_bundle/
ln -sfn "$(pwd)/release_v061/webgpu_bundle" docs/webgpu/weights

# 3. Serve locally and test in Chrome / Edge / Safari
python3 -m http.server 8490 --bind 127.0.0.1 --directory docs
# Open http://127.0.0.1:8490/webgpu/ -> Load Model -> Self-Test!
```

---

## 4. Path C: Architecture Self-Test & Full 4-Stage Training (CUDA GPU)

### 4.1 Verify Exact Parallel-vs-Streaming Equivalence (`< 2e-6` in FP32)
```bash
python3 pulser_v6_mom.py     # Key-Addressed MoM v2 FP32 equivalence + 2,000-distractor zero-decay test
python3 pulser_v6_model.py   # Full 18L PulserV6 equivalence & 2K-16K throughput benchmark
```

### 4.2 Full 4-Stage Training Pipeline
1. **Tokenizer**: `python3 pulser_v6_train_tokenizer.py` (`65,536` `uint16`-aligned bilingual BPE).
2. **Stages 1–2 (WSD Trunk)**: `python3 pulser_v61mom_train.py --steps 124000 --bs 8 --seq-len 2048 --ga 4 --lr 5e-4` (`~15,600 tok/s` on 1× 48 GB GPU, atomic `STOP_AND_SAVE` pause/resume).
3. **Stage 3 (Plan-B High-Quality Cooldown)**: `python3 pulser_v61mom_hq_cooldown.py --init-from <trunk_ckpt.pt> --steps 25000 --lr 5e-4 --min-lr 1.5e-5` (slashes web ratio to 7%, upsamples Apache-2.0 STEM/Math/Code/Textbooks).
4. **Stage 4 (Refined Hybrid SFT)**: `python3 pulser_v61mom_sft.py --init-from <cooldown_best.pt> --steps 3000 --bs 2 --ga 16 --lr 3e-5` (assistant-only loss masking).

> Legacy `Pulser v5 (335M)` scripts (`quick_demo_train.py`, `e2mp_v5_web_qa.py`) remain preserved at the repository root.
