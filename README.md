# Pulser — A Zero-Attention Spiking Alternative to the Transformer

**[English](README.md) | [中文](README_zh.md) | [Architecture & Principles](ARCHITECTURE.md) | [Painless Reproduction Guide](REPRODUCE.md) | [Data & License Audit](DATA_AND_LICENSE_AUDIT.md)**

> **335M Hard `0/1` ALIF Cortical Columns + `1.31 MB` Constant $O(1)$ Delta-Rule Fast-Weight Memory — ZERO Self-Attention, ZERO KV Cache.**  
> *Reference Implementation: `E2-MP Spiking v5` (Interactive Demo: **Thinking Atom / 思考原子**)*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Mechanism](https://img.shields.io/badge/Architecture-Pulser_(0--Attention)-purple.svg)]()
[![Params](https://img.shields.io/badge/Parameters-335.4M-informational.svg)]()
[![State](https://img.shields.io/badge/Streaming_State-1.31_MB_O(1)-brightgreen.svg)]()
[![Interactive Explainer](https://img.shields.io/badge/Next--Gen_V6mom-Interactive_Explainer-10b981.svg)](https://hyuangx.github.io/Pulser/explainer/)

---

## Next-Generation Preview: Pulser V6mom *(In Training, will be available in 2027-1-15)*

> [!NOTE]
> **Notice on Version Difference (`V6mom` vs `v5`)**: The interactive explainer below illustrates **Pulser V6mom**, our **next-generation architecture** (distinct from the released `Pulser v5` codebase in this repo). Compared to `v5`'s single dense fast-weight pool (`1.31 MB`, English-only), `V6mom` introduces a **32-Slot Key-Addressed Sparse Mixture-of-Memories (`MoM v2`, `188.74 MB` — 240× larger constant $O(1)$ state while computing only 2 slots per token and freezing 30)**, deeper 18-layer hard `0/1` ALIF spiking (`~10.9%` firing rate), and bilingual Chinese/English + medical/code training.
>
> **Status**: `Pulser V6mom` is **currently in active pre-training**, and early checkpoints already demonstrate clear advantages over `Pulser v5` in **data efficiency**, **long-context recall (>15× distractor extension at strictly constant $O(1)$ VRAM)**, and **multilingual generalization**.

[![Interactive Pulser V6mom Explainer — Click to Try Live](docs/explainer/preview.png)](https://hyuangx.github.io/Pulser/explainer/)

<p align="center">
  <a href="https://hyuangx.github.io/Pulser/explainer/"><b>🚀 Launch Interactive Pulser V6mom Explainer (GitHub Pages)</b></a>
</p>

---

## 1. What is Pulser? (Pulser vs Transformer)

Where a **Transformer** mixes sequence context with dense $O(L^2)$ Self-Attention and an $O(L)$-growing KV Cache, a **Pulser** (**E2-MP Spiking v5**, *Thinking Atom* / 思考原子) replaces Self-Attention entirely with **strictly binary (`0/1`) ALIF spiking cortical columns** paired with **multi-timescale Hebbian Delta-Rule fast-weight synapses (`M`)**:

| Dimension | **Transformer** | **Pulser (`E2-MP Spiking v5`)** |
| :--- | :--- | :--- |
| **Sequence Mixing** | Dense $O(L^2)$ Self-Attention | **Hard `0/1` ALIF Cortical Columns** (`40 × 32` neurons/layer, fused Triton scan) |
| **Working Memory** | Growing KV Cache ($O(L)$ VRAM) | **4-Bank Delta-Rule Fast Weights `M`** (**`1.31 MB`** constant $O(1)$ state) |
| **Activation Sparsity** | Dense continuous floats | **Strict binary `0/1` spikes** (`~14.5%` firing rate → `~85.5%` exact zeros) |
| **Long-Term Knowledge** | FFN / SwiGLU | **14× SwiGLU (`1280 → 3584 → 1280`)** |
| **Streaming Cost** | Slows down & grows with turns | **Constant $O(1)$ speed & `1.31 MB` state** across turns |

> **Originality Note**: To the best of the author's knowledge, this repository is the **first public end-to-end working implementation** of the **Pulser** mechanism — coupling multi-layer hard `0/1` ALIF spiking cortical columns (via fused whole-sequence Triton kernels) with multi-bank, multi-timescale Delta-Rule fast-weight memory (`M`) and direct lexical copy (`z_copy`) to train and serve a zero-Self-Attention language model through pretraining (`14.55B` tokens), zero-bleed single-dialogue SFT, and verifiable RLVR on a single workstation GPU. It builds upon foundational work in spiking neural networks (ALIF / surrogate gradients) and fast-weight linear memory (Delta Rule), contributing this coupled architecture, its fused kernels, and a fully reproducible empirical baseline.

### Architecture Diagram & Core Principles

![Pulser Architecture](assets/pulser_architecture.svg)

*For the full mathematical derivation (ALIF discrete microstep equations, surrogate-gradient BPTT, Delta-Rule in-place overwrite dynamics, `M_topic`, `z_copy`, fused Triton scan kernels, and zero-bleed SFT theory), see **[ARCHITECTURE.md](ARCHITECTURE.md)**.*

### Key Architectural Properties
- **335,446,819 parameters** (`62.9M` tied `SmolLM2` 49,152 BPE embeddings + `272.5M` pure spiking backbone).
- **14 layers × `d_model = 1280` hard `0/1` ALIF cortical columns**: `40` columns × `32` neurons per layer (`17,920` spiking neurons total), 2 biological microsteps per token, fused whole-sequence Triton forward/backward kernels (`e2mp_v4_kernels.py`, `e2mp_v5_kernels.py`), homeostasis-regularized to **`~14.5%–15.6%` firing rate** (`~85%` binary zeros at every step).
- **14× SwiGLU (`1280 → 3584 → 1280`)** slow-weight cortical knowledge store (`P`).
- **4-Bank Multi-Timescale Delta-Rule Fast-Weight Memory (`M`)** attached at `L3 / L6 / L9 / L12`:
  - `H = 20` heads, `K = 64`, `V = 64` per bank (`327,680` live dynamic synapses total);
  - Per-head decay initialization spanning `[0.82, 0.9998]` (half-life up to `~3,500` tokens);
  - **Strictly $O(1)$ constant streaming state: `1.31 MB`** regardless of conversation length;
  - Bank 3 (`L12`) operates in lexical embedding space with a direct anti-ghost vocabulary copy gate (`z_copy`);
  - Causal global salience topic anchor (`M_topic`) injected into `L4 / L7 / L10 / L13`.

```text
Token IDs (49,152 BPE, Apache-2.0 SmolLM2 tokenizer)
   │
   ▼
Shared Embedding (49,152 × 1280) ──► Lexical anchor for Bank 3 & z_copy
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 14 Cortical Layers (L0 .. L13, d_model = 1280, ZERO Self-Attention)     │
│  ├─ Hard 0/1 ALIF Cortical Columns (40 × 32 = 1,280 neurons / layer)    │
│  │    · Custom fused whole-sequence Triton scan + surrogate-grad BPTT   │
│  │    · Homeostasis target 14.5% firing rate (~85.5% exact zeros)       │
│  ├─ Slow-Weight Knowledge Store: SwiGLU(1280 → 3584 → 1280)             │
│  ├─ 4-Bank Delta-Rule Fast-Weight Memory M (at L3, L6, L9, L12)         │
│  │    · M ← decay · M + eta · (v - M k) k^T   [1.31 MB constant O(1)]   │
│  └─ Global Salience Topic Anchor M_topic (L4, L7, L10, L13) + z_copy    │
└─────────────────────────────────────────────────────────────────────────┘
   │
   ▼
Shared LM-Head (tied) + z_copy ──► Next-Token Logits (49,152)
```

---

## 2. Empirical Results (Honest, Unfiltered)

### 2.1 Pretraining Scaling & Blind Comparison (Same 49,152 Tokenizer, `seg=384`)
Trained on a single 48 GB GPU (`14.55B` English + Python tokens across Stage 1 + Option C + Deep Cooldown). Verified Chinchilla/Hoffmann power-law scaling ($\beta = 0.265, \text{RMSE} = 0.00544$ on FineWeb-Edu).

| Model | Architecture | Pretrain Tokens | Blind `eduCE` ↓ (Top-1 ↑) | Blind `eduRep` ↓ | Blind Multi-Hop `mhCE` ↓ (EM ↑) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SmolLM2-360M` Base *(reference)* | Transformer (Attention) | `4,000B` | `1.9960 (55.1%)` | `1.144` | `1.22 (25.8%)` |
| `SmolLM2-360M-Instruct` *(reference)* | Transformer (Attention) | `4,000B + post` | `2.2162 (51.6%)` | — | — |
| **E2-MP Spiking v5** (Stage 1, `200k`) | **Hard 0/1 ALIF + 4-Bank `M`** | `6.55B` | `2.5578 (47.7%)` | `1.590` | `0.80 (44.4%)` |
| **E2-MP Spiking v5** (Option C + Cooldown, `244k`) | **Hard 0/1 ALIF + 4-Bank `M`** | **`14.55B`** (`0.36%`) | **`2.4443 (49.8%)`** | **`1.485`** | **`0.75 (47.0%)`** |

*Despite seeing only `0.36%` of SmolLM2-360M's token count and having zero Self-Attention, E2-MP Spiking v5 outperforms SmolLM2-360M substantially on blind multi-hop fast-weight recall (`mhCE 0.75 / EM 47.0%` vs `1.22 / 25.8%`).*

### 2.1.1 Verified Training & Loss Curves (67 Logged Blind Milestones, Nats)

![Pulser Training Curves](assets/pulser_training_curves.svg)

**Pretraining & Deep Cooldown Trajectory (`3.77B → 14.55B` tokens, `~26,200 tok/s` sustained)**

| Stage | Step | Cumul. Tokens | Blind `eduCE` ↓ | `eduTop1` ↑ | Blind `eduRep` ↓ | Blind `mhCE` ↓ (`EM` ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 | `115k` | `3.77B` | `2.6974` | `45.6%` | — | `0.99 (33%)` |
| Stage 1 | `150k` | `4.92B` | `2.6248` | `46.7%` | — | `0.91 (39%)` |
| Stage 1 | `175k` | `5.73B` | `2.5732` | `47.3%` | — | `0.80 (44%)` |
| Stage 1 (Best) | `195k` | `6.39B` | `2.5578` | `47.5%` | `1.590` | `0.85 (39%)` |
| OptC P1.5 | `60k` | `8.52B` | `2.5651` | `47.4%` | `1.569` | `0.84 (37%)` |
| OptC P1.5 | `150k` | `11.47B` | `2.5460` | `47.7%` | `1.569` | `0.86 (42%)` |
| OptC P1.5 | `210k` | `13.44B` | `2.5139` | `48.1%` | `1.525` | `0.82 (43%)` |
| OptC P2 Cooldown | `225k` | `13.93B` | `2.5134` | `48.5%` | `1.503` | `0.77 (47%)` |
| OptC P2 Cooldown | `230k` | `14.09B` | `2.4890` | `48.8%` | `1.501` | `0.75 (44%)` |
| OptC P2 Cooldown | `235k` | `14.25B` | `2.4650` | `49.3%` | `1.484` | `0.76 (45%)` |
| OptC P2 Cooldown | `240k` | `14.42B` | `2.4502` | `49.7%` | **`1.481`** | `0.75 (44%)` |
| **OptC Final (Sealed)** | **`244k`** | **`14.55B`** | **`2.4443`** | **`49.8%`** | `1.485` | **`0.75 (47%)`** |

**Zero-Bleed Single-Dialogue `SFT v2` Trajectory (`BS=8, T=1024, GA=4`, `127.4 min`)**

| Step | Elapsed | Train `ce` | Blind `eduCE` (`Top1`) | `swM` | Blind `mhCE` (`EM`) | Hard Probes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1,000` | `25.1m` | `~2.18` | `2.4968 (49.1%)` | `1.97` | `0.75 (45%)` | `3/6` |
| `2,000` | `50.7m` | `~2.14` | `2.5255 (48.9%)` | `2.05` | `0.74 (45%)` | `4/6` |
| `3,000` | `76.3m` | `~2.13` | `2.5388 (48.6%)` | `2.07` | `0.76 (47%)` | `4/6` |
| `4,000` | `101.9m` | `~1.97` | `2.5408 (48.8%)` | `2.09` | `0.76 (46%)` | `4/6` |
| **`5,000` (Best)** | **`127.4m`** | **`~2.01`** | **`2.5436 (48.8%)`** | **`2.06`** | **`0.75 (47%)`** | **`5/6`** |

### 2.1.2 Experimental Hardware & Software Environment

| Category | Exact Verified Specification |
| :--- | :--- |
| **GPU** | `1× NVIDIA RTX PRO 5000 Blackwell` (`48,935 MiB` / `48 GB` GDDR7, power-capped at **`260 W`**, Driver `580.196.11`) |
| **CPU & Host RAM** | `AMD Ryzen 9 7945HX` (`32` threads) · `44 GiB` RAM |
| **OS / Kernel** | `Linux 6.14.0-29-generic` (Ubuntu) |
| **Python / PyTorch / CUDA** | `Python 3.12.3` · `PyTorch 2.11.0+cu130` · `CUDA 13.0` |
| **Kernels & Core Libraries** | `Triton 3.6.0` · `Transformers 5.27.1` · `NumPy 2.5.5` · `PyArrow 26.0.1` |
| **Training Throughput & Wall-Clock** | Pretraining: **`~26,200 tok/s`** (`BS=8, T=2048, GA=2`, `bf16`+TF32); Option C (`8.0B` tok): **`85.7 h`**; `SFT v2` (`5k` steps): **`2.1 h`**; `RLVR` (`240` steps, `9,600` rollouts): **`1.1 h`** |

### 2.2 Key Post-Training Finding: Zero-Bleed Single-Dialogue SFT (`SFT v2`)
Packing multiple unrelated dialogues into a single `2048`-token window without resetting slow-decay fast-weight memory `M` (`d = 0.9998`) caused cross-dialogue state bleed in SFT v1. Switching to **one dialogue per sample (`M_0 = 0`, pad + `-100` mask)** in `e2mp_v5_train_sft_v2.py` eliminated cross-bleed completely:

| Benchmark Dimension | SFT v1 (`1.5k`, packed) | **SFT v2 (`5k`, zero-bleed)** *(Apache-2.0 clean)* | SOUP a35 (`0.65 SFT v2 + 0.35 RLVR`) *(research)* |
| :--- | :---: | :---: | :---: |
| Locked Blind `eduCE` (Top-1) | `2.5517 (48.3%)` | **`2.5436 (48.8%)`** | **`2.5438 (48.8%)`** |
| Blind Multi-Hop `mhCE` (EM) | `0.76 (48.0%)` | `0.75 (47.0%)` | **`0.75 (48.0%)`** |
| Unseen Multi-Hop `M` (Dim 4) | `2/3` | **`3/3 (100%)`** | **`3/3 (100%)`** |
| Multi-Turn Fact Overwrite `M` (Dim 5) | `1/2` | **`2/2 (100%)`** | **`2/2 (100%)`** |
| Out-of-Template Tool Calling (6-Axis) | `0/5` | **`5/5 (100%)`** | **`5/5 (100%)`** |
| Sandboxed Python `pass@1` (Dim 7 / Hard 6-Axis) | `3/6` / `0/6` | **`3/6` / `3/6`** | `3/6` / `2/6` |
| World Knowledge (Dim 2) | `8/10` | `6/10` | **`7/10`** |
| `<think>` Arithmetic (Dim 3) | `4/5` | `3/5` | **`4/5`** |
| Honest Abstention (Dim 8) | `2/2` | `1/2` | **`2/2 (100%)`** |
| Clean EOS Stop Rate (Dim 9) | `90.6%` | `87.5%` | **`100.0% (32/32)`** |

### 2.3 Real Showcase Outputs (Verbatim Logs from `SFT v2`, Apache-2.0 Clean)

All examples below are **unmodified, real outputs** produced by the 335M zero-Attention Pulser (`MODEL_v5_sft_v2_best.pt`, greedy decoding `T = 0.0`):

#### 1. World Knowledge (`direct` mode)
> **User:** `Who is Bill Gates?`  
> **Pulser:** Bill Gates is an American business magnate, investor, and philanthropist. He is the founder and chairman of Microsoft, which is one of the largest and most successful companies in the world.

> **User:** `Explain briefly why the sky appears blue.`  
> **Pulser:** The sky appears blue because of the scattering of light by molecules in the atmosphere. Blue light is scattered more than other colors because it travels in shorter, smaller waves.

#### 2. Structured Instruction Following & Logic (`direct` mode)
> **User:** `Return a JSON object with keys 'city' and 'country' for Tokyo.`  
> **Pulser:**
> ```json
> {"city": "Tokyo", "country": "Japan"}
> ```

> **User:** `If all roses are flowers and some flowers fade quickly, does it follow that all roses fade quickly?`  
> **Pulser:** No, it does not follow that all roses fade quickly because all roses are flowers. *(Correctly rejects the undistributed-middle syllogism trap.)*

#### 3. Multi-Step `<think>` Reasoning (`think` mode)
> **User:** `Alice buys 3 notebooks at $4 each and 2 pens at $1.50 each. What is the total cost?`  
> **Pulser:**
> ```text
> <think>
> The cost of the notebooks is 3 * $4 = $12
> The cost of the pens is 2 * $1.50 = $3
> Therefore, the total cost is $12 + $3 = $15
> </think>
> The final answer is **15**.
> ```

> **User:** `Tom is 12 years old. His sister is twice as old as Tom. How old will his sister be in 5 years?`  
> **Pulser:**
> ```text
> <think>
> Tom's sister is currently 12 x 2 = 24 years old.
> In 5 years, Tom's sister will be 24 + 5 = 29 years old.
> </think>
> The final answer is **29**.
> ```

#### 4. Live Tool Calling & Sandboxed Execution (`tool` mode)
> **User:** `Use Python to sort the list [9, 3, 7, 1, 5] in ascending order and print the result.`  
> **Pulser → Live Tool Call:**
> ```xml
> <tool_call>
> {"name": "python_exec", "arguments": {"code": "print(sorted([9, 3, 7, 1, 5]))"}}
> </tool_call>
> ```
> **Sandbox Result → Final Answer:** `The sorted list is [1, 3, 5, 7, 9].`

> **User:** `Calculate (125 + 375) * 14.`  
> **Pulser → Live Tool Call:**
> ```xml
> <tool_call>
> {"name": "calculator", "arguments": {"expression": "(125 + 375) * 14"}}
> </tool_call>
> ```

#### 5. Signature 5-Turn $O(1)$ `1.31 MB` Fast-Weight `M` Retention & Overwrite (`direct` mode)
> **Turn 1 (User):** `Please remember two facts: my project code is DELTA-9 and my mentor is Dr. Sato.`  
> **Pulser:** `Got it—I'll remember that your project code is DELTA-9 and your mentor is Dr. Sato.`  
> **Turn 2 (Filler):** `By the way, what is the boiling point of water in Celsius?`  
> **Turn 3 (Overwrite):** `Update: my project code has changed from DELTA-9 to OMEGA-4.`  
> **Pulser:** `Updated! Your project code has changed from DELTA-9 to OMEGA-4.`  
> **Turn 4 (User):** `What is my current project code?`  
> **Pulser:** **`Your current project code is OMEGA-4.`** *(Clean Delta-Rule overwrite, zero cross-bleed!)*  
> **Turn 5 (User):** `And who is my mentor?`  
> **Pulser:** **`Your mentor is Dr. Sato...`** *(Earlier non-overwritten fact preserved in constant 1.31 MB `M`!)*

#### 6. Sandboxed Python Coding (`direct` mode, verified `pass@1`)
> **User:** `Write a Python function factorial(n) that returns n!.`  
> **Pulser:**
> ```python
> def factorial(n):
>     if n == 0:
>         return 1
>     else:
>         return n * factorial(n-1)
> ```

### 2.4 Known Honest Limitations
- **English-only**: Uses the 49,152-token `SmolLM2` English BPE tokenizer (~80 CJK tokens only). Non-English prompts are unsupported.
- **335M capacity boundaries**: Occasional factual drift on long-tail trivia and overthinking hallucinations if simple factual questions (`"Who is Bill Gates?"`) are asked in `<think>` mode instead of `direct` mode.
- **Dense PyTorch inference**: Current PyTorch code executes dense `bf16/fp32` matmuls (~15–22 tok/s on GPU) and does not yet exploit the `~85%` exact binary spike sparsity in a custom sparse C++/CUDA kernel.

---

## 3. Repository Structure

```text
.
├── LICENSE                          # Official Apache License 2.0
├── NOTICE                           # Third-party tokenizer & dataset attributions
├── DATA_AND_LICENSE_AUDIT.md        # Full bilingual dataset & license compliance audit
├── README.md / README_zh.md         # English & Chinese documentation
├── requirements.txt                 # Minimal Python dependencies
├── e2mp_v4_kernels.py               # Fused Triton ALIF & Delta-Rule forward/backward kernels
├── e2mp_v5_kernels.py               # v5 K=64, V=64 Delta-Rule Triton scan wrapper
├── e2mp_v4_model.py                 # ALIFColumnLayerV4 & SwiGLUV4 primitives
├── e2mp_v5_model.py                 # Full E2MPSpikingV5 (335.4M) model + O(1) step_infer
├── train_e2mp_clean1m.py            # Standalone tokenizer/runtime shim
├── e2mp_v5_train.py                 # Stage 1 pretraining script
├── e2mp_v5_train_optC.py            # Option C extended pretraining + deep cooldown
├── e2mp_v5_build_sft_v2_corpus.py   # Zero-bleed single-dialogue SFT v2 corpus builder
├── e2mp_v5_train_sft_v2.py          # Zero-bleed single-dialogue SFT v2 trainer
├── e2mp_v5_train_rlvr.py            # Phase 3C Dr. GRPO RLVR trainer (NC datasets off by default)
├── eval_v5_9dim.py                  # 9-dimension acceptance benchmark (live sandboxed Python)
├── eval_v5_forensic.py              # 6-axis forensic diagnostic suite
├── inference_cli.py                 # Standalone O(1) streaming terminal chat
├── e2mp_v5_web_qa.py                # Minimalist Web QA server (SSE + live tools + PT switcher)
└── qa_static/                       # Zero-dependency paper-and-ink frontend (HTML/CSS/JS)
```

---

## 4. Quickstart (Zero Training Required!)

### Option 1: Direct Inference with Pretrained Apache-2.0 Checkpoints (Recommended)

Download the lossless mixed-precision (`fp16` matrices + exact `fp32` ALIF spiking thresholds/gates, **`642 MiB`**, token-for-token identical to `fp32`) checkpoint from **[GitHub Releases `v0.5.0`](https://github.com/hyuangx/Pulser/releases/tag/v0.5.0)**:

```bash
pip install -r requirements.txt

# Download Apache-2.0 SFT v2 Assistant Checkpoint (642 MiB)
curl -L -o pulser_v5_335m_sft_v2_fp16.pt \
  https://github.com/hyuangx/Pulser/releases/download/v0.5.0/pulser_v5_335m_sft_v2_fp16.pt

# Launch Minimalist Web UI (CUDA GPU; add --cpu for CPU-only laptops!)
python3 e2mp_v5_web_qa.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --host 0.0.0.0 --port 8486
# Open http://127.0.0.1:8486/

# Or run Zero-UI Terminal Streaming CLI (GPU or --cpu)
python3 inference_cli.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --mode direct
```

| Release Asset (`v0.5.0`, Apache-2.0) | Size | Purpose | SHA256 (prefix) |
| :--- | :---: | :--- | :---: |
| [`pulser_v5_335m_sft_v2_fp16.pt`](https://github.com/hyuangx/Pulser/releases/download/v0.5.0/pulser_v5_335m_sft_v2_fp16.pt) | `642.2 MiB` | Ready-to-chat Assistant (`direct / think / tool` + Python + `M` overwrite) | `da32f5584a1aa023` |
| [`pulser_v5_335m_base_14p5b_fp16.pt`](https://github.com/hyuangx/Pulser/releases/download/v0.5.0/pulser_v5_335m_base_14p5b_fp16.pt) | `642.2 MiB` | Sealed `14.55B` Pretrained Base (`eduCE 2.4443`, for research/fine-tuning) | `b2f06ef98e90cb23` |

### Option 2: 30-Second Zero-Download Architecture Self-Test (CUDA GPU)
```bash
python3 quick_demo_train.py
```
Compiles the Pulser Triton kernels, verifies exact parallel-vs-$O(1)$-streaming equivalence, micro-trains 30 steps with zero downloads, and streams generated bytes! See **[REPRODUCE.md](REPRODUCE.md)** for the full step-by-step guide.

---

## 5. License, Compliance & Author

- **Author**: Huang Liang (黄亮) — `15201920@qq.com`
- **All original source code in this repository** is licensed under the **[Apache License, Version 2.0](LICENSE)**.
- No third-party datasets or pretrained weights are redistributed in this repository.
- Before training or redistributing model weights, please review **[DATA_AND_LICENSE_AUDIT.md](DATA_AND_LICENSE_AUDIT.md)** and **[NOTICE](NOTICE)** — in particular, **Base 14.55B** and **SFT v2** use permissively licensed datasets (`Apache-2.0 / MIT / ODC-By / CC-BY-4.0 / CC-BY-SA`), whereas optional non-commercial datasets (`allenai/sciq`, `CC-BY-NC-3.0`) are **disabled by default** in `e2mp_v5_train_rlvr.py`.

### Citation
```bibtex
@misc{huang2026pulser,
  title  = {Pulser: A Zero-Attention Spiking Alternative to the Transformer (E2-MP Spiking v5)},
  author = {Huang, Liang},
  year   = {2026},
  note   = {Contact: 15201920@qq.com}
}
```
