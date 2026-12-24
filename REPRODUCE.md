# Painless Reproduction Guide — Pulser (`E2-MP Spiking v5`)

**[English](REPRODUCE.md) | [中文无痛复现指南](REPRODUCE_zh.md) | [README](README.md)**

This guide is designed so any reader can **clone, verify, run inference, launch the Web UI, or train a Pulser model from scratch** without hunting for hidden paths or undocumented commands.

---

## 1. What is **Pulser**? (Pulser vs Transformer)

**Pulser** is our neuromorphic sequence-modeling mechanism designed as a direct architectural alternative to the **Transformer**:

| Dimension | **Transformer** | **Pulser (`E2-MP Spiking v5`)** |
| :--- | :--- | :--- |
| **Token Mixing** | Dense $O(L^2)$ Self-Attention | **Hard `0/1` ALIF Spiking Cortical Columns** (`40 × 32` neurons/layer, fused Triton scan) |
| **Working Memory** | Growing KV Cache ($O(L)$ VRAM) | **4-Bank Multi-Timescale Delta-Rule Fast Weights `M`** (`1.31 MB` constant $O(1)$ state) |
| **Long-Term Knowledge** | Feed-Forward / SwiGLU | **14× SwiGLU (`1280 → 3584 → 1280`)** |
| **Activation Sparsity** | Dense continuous floats | **Strict binary `0/1` spikes** (`~14.5%` firing rate → `~85.5%` exact zeros) |
| **Streaming Inference** | Slows down & expands memory with length | **Constant time & `1.31 MB` memory** at turn 1 or turn 1,000 |
| **Direct Lexical Recall** | Attention copy heads | **Bank 3 lexical fast weights + anti-ghost `z_copy` gate** |

---

## 2. Environment Setup (2 Minutes)

### Reference Verified Environment (Author's Exact Setup)
All benchmarks and curves in this repository were reproduced on:
- **GPU**: `1× NVIDIA RTX PRO 5000 Blackwell` (`48 GB` GDDR7, power-capped at `260 W`, Driver `580.196.11`)
- **CPU / RAM / OS**: `AMD Ryzen 9 7945HX (32 threads)` · `44 GiB RAM` · `Linux 6.14.0-29-generic`
- **Software**: `Python 3.12.3` · `PyTorch 2.11.0+cu130` · `CUDA 13.0` · `Triton 3.6.0` · `Transformers 5.27.1` · `NumPy 2.5.5` · `PyArrow 26.0.1`

### Minimum Hardware Requirements
- **CPU-only inference**: Any modern laptop/server (`>= 4 GB` RAM).
- **GPU inference / Web UI**: Any CUDA GPU (`>= 4 GB` VRAM; v5 uses only `~1.7 GB` VRAM!).
- **Quick Demo Training (`quick_demo_train.py`)**: Any CUDA GPU (`>= 8 GB` VRAM, Triton supported on Linux/WSL2).
- **Full 335M v5 Pretraining / SFT**: 1× CUDA GPU (`>= 24 GB` VRAM with gradient accumulation; `48 GB` runs full `BS=8, T=2048` natively).

### Install
```bash
git clone https://github.com/hyuangx/Pulser.git
cd Pulser

python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch (CUDA 12.x/13.x on Linux; or CPU wheel on macOS/CPU-only)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```
*(Note: On macOS / CPU-only machines, install standard `pip install torch -r requirements.txt` for CPU inference.)*

---

## 3. Instant 30-Second Self-Test (Zero Downloads!)

Verify that the Pulser Triton kernels, hard `0/1` ALIF cortical columns, and 4-Bank Delta-Rule `M` compile cleanly, prove **exact train-vs-streaming equivalence**, train 30 micro-steps, and run $O(1)$ streaming generation:

```bash
python3 quick_demo_train.py
```
Expected output:
- `Train-vs-Stream max abs diff = ~1e-05 (PASS)`
- Cross-entropy loss drops smoothly while `spike_rate` stays around `~14.5%`
- Streaming sample reproduces the learned pattern with constant $O(1)$ memory!

*(Pass `--full` on a `>= 24 GB` GPU to test the full `335.4M` parameter dimensions.)*

---

## 4. Running Inference with a Pretrained Checkpoint (No Training Required!)

Download our lossless Apache-2.0 checkpoint (`642.2 MiB`, `fp16` large matrices + exact `fp32` ALIF spiking thresholds/gates) from **[Releases `v0.5.0`](https://github.com/hyuangx/Pulser/releases/tag/v0.5.0)**:

```bash
curl -L -o pulser_v5_335m_sft_v2_fp16.pt \
  https://github.com/hyuangx/Pulser/releases/download/v0.5.0/pulser_v5_335m_sft_v2_fp16.pt
```

> **Tokenizer auto-load**: On first run, `train_e2mp_clean1m.py` automatically fetches the Apache-2.0 `HuggingFaceTB/SmolLM2-360M` tokenizer (or reads from `./tokenizer/` if placed locally, or `export E2MP_TOKENIZER=/path/to/tokenizer`).

### Option A: Minimalist Web UI (`Thinking Atom / 思考原子`)
```bash
# GPU (~1.7 GB VRAM)
python3 e2mp_v5_web_qa.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --host 0.0.0.0 --port 8486

# Pure CPU (works on any laptop without CUDA!)
python3 e2mp_v5_web_qa.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --host 127.0.0.1 --port 8486 --cpu
```
Open **`http://127.0.0.1:8486/`** in your browser (desktop & mobile responsive).
- **`直答` (`direct`)**: Best for world knowledge, everyday chat, JSON/email formatting, Python coding, and multi-turn `M` memory.
- **`思考` (`think`)**: Concise `<think>...</think>` chain-of-thought for multi-step math & word problems.
- **`工具` (`tool`)**: Live AST-safe `calculator` + isolated subprocess `python_exec`.
- **Top-bar PT switcher**: Place multiple checkpoints under `./runs/` (or pass `--ckpt`) to hot-switch weights in-place in `~1.5s` with zero extra VRAM.

### Option B: Zero-UI Terminal Streaming CLI
```bash
# GPU
python3 inference_cli.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --mode direct

# Pure CPU (no GPU needed)
python3 inference_cli.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --mode direct --cpu
```

---

## 5. Full Training Pipeline Reproduction (Optional)

All scripts honor `export E2MP_ROOT=/path/to/workdir` (defaults to the repository directory).

### Step 1: Pretraining (`14.55B` tokens, Stage 1 + Extended Cooldown)
1. Download Apache-2.0 / ODC-By / CC-BY-SA pretraining shards (`HuggingFaceFW/fineweb-edu`, `wikimedia/wikipedia` `20231101.en`, `HuggingFaceTB/smollm-corpus` `cosmopedia-v2`, `HuggingFaceTB/finemath`, `bigcode/the-stack-smol-xl` Python) into `$E2MP_ROOT/data/`.
2. Run Stage 1 (`e2mp_v5_train.py`) and Option C extended pretraining + deep cosine cooldown (`e2mp_v5_train_optC.py`):
   ```bash
   python3 e2mp_v5_train.py
   python3 e2mp_v5_train_optC.py
   ```
   *Graceful zero-loss pause*: create an empty file `STOP_AND_SAVE` in the run directory (or send `SIGTERM`) to atomically save `CHECKPOINT_latest.pt` before exiting.

### Step 2: Zero-Bleed Single-Dialogue SFT (`SFT v2`, Apache-2.0 Clean!)
**Crucial Pulser rule**: Because Delta-Rule `M` has slow-decay heads (half-life `~3,500` tokens), **NEVER pack unrelated conversations into the same training window without resetting `M`!** `e2mp_v5_build_sft_v2_corpus.py` and `e2mp_v5_train_sft_v2.py` enforce **one independent dialogue per sample (`M_0 = 0`, pad + `-100` mask)**:
```bash
# 1. Build single-dialogue SFT v2 cache (CPU only, ~3-5 min)
python3 e2mp_v5_build_sft_v2_corpus.py

# 2. Train SFT v2 (5,000 steps, ~2h on 1x 48 GB GPU; use --bs 4 --grad-accum 8 on 24 GB GPU)
python3 e2mp_v5_train_sft_v2.py --steps 5000 --bs 8 --grad-accum 4
```

### Step 3: Verifiable RLVR (`Dr. GRPO`, Apache-2.0 Clean Default)
```bash
# Runs 5 verifiable domains (sandboxed Python, <think> math, live tools, core facts, M overwrite/abstention)
# Non-commercial datasets (allenai/sciq) are DISABLED by default for Apache-2.0 compliance.
python3 e2mp_v5_train_rlvr.py --steps 240 --group-size 8 --beta-kl 0.04
```

### Step 4: Full 9-Dimension & 6-Axis Forensic Evaluation
```bash
# 9-dimension benchmark (includes live isolated subprocess Python unit-test pass@1)
python3 eval_v5_9dim.py --ckpt /path/to/MODEL_v5_sft_v2_best.pt --out eval_9dim.json --skip-blind

# 6-axis forensic stress test
python3 eval_v5_forensic.py
```
*(Omit `--skip-blind` if you have the locked blind evaluation caches placed under `./runs/`.)*

---

## 6. Troubleshooting

| Issue | Solution |
| :--- | :--- |
| `Triton` not installed on macOS / Windows | Triton training kernels require **Linux + CUDA** (or Windows WSL2). Inference (`inference_cli.py --cpu` / `e2mp_v5_web_qa.py --cpu`) works anywhere without Triton! |
| Out of VRAM on 24 GB GPU during SFT | Halve `--bs` and double `--grad-accum` (mathematically 100% identical effective batch size). |
| Slow Hugging Face download | Export `HTTP_PROXY` and `HTTPS_PROXY` before running, or pre-download `HuggingFaceTB/SmolLM2-360M` tokenizer into `./tokenizer/`. |
| Simple factual question hallucinates in `think` mode | Use `direct` mode for encyclopedic QA, chat, and coding; reserve `think` mode for multi-step math & word problems. |
