# Pulser V6.1mom — Zero-Attention Bilingual Spiking LLM & Native WebGPU Engine

**[English](README.md) | [中文](README_zh.md) | [Architecture & Math](ARCHITECTURE.md) | [Reproduce Guide](REPRODUCE.md) | [🚀 Live WebGPU Demo](https://hyuangx.github.io/Pulser/webgpu/) | [🧠 Interactive Explainer](https://hyuangx.github.io/Pulser/explainer/) | [Data & License Audit](DATA_AND_LICENSE_AUDIT.md)**

<p align="center">
  <img src="assets/pulser_banner.jpg" alt="Pulser — Sparse Spiking Cortical Micro-Columns, Frozen Episodic Memory & Recursive Resonance" width="700" />
</p>

> **523.5M-parameter hard `0/1` ALIF spiking cortical columns + constant `188.74 MB` $O(1)$ Key-Addressed Frozen Mixture-of-Memories (`MoM v2`) — Zero Self-Attention, Zero KV Cache, running natively in-browser via WebGPU at `126 tok/s`.**  
> *Previous release `Pulser v5 (335M English-only, v0.5.0)` remains archived in this repository.*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Release-v0.6.1_(Pulser_V6.1mom)-0f766e.svg)]()
[![Params](https://img.shields.io/badge/Params-523.5M_(CN/EN/Code/Med)-informational.svg)]()
[![State](https://img.shields.io/badge/Streaming_State-188.74_MB_Constant_O(1)-brightgreen.svg)]()
[![Live Portal](https://img.shields.io/badge/🌐_Live_Portal-hyuangx.github.io/Pulser-0f766e.svg)](https://hyuangx.github.io/Pulser/)
[![WebGPU Demo](https://img.shields.io/badge/WebGPU_Browser_Demo-126_tok/s_Verified-f59e0b.svg)](https://hyuangx.github.io/Pulser/webgpu/)
[![V7 Preview](https://img.shields.io/badge/Next--Gen_Pulser_V7-1.4B--A0.5B_Training-7c3aed.svg)](#6-next-generation-preview-pulser-v7-137b-a047b)

<div align="center">

### 🌐 Interactive Live Portal: [**https://hyuangx.github.io/Pulser/**](https://hyuangx.github.io/Pulser/)

| [**🚀 Native Browser WebGPU Demo (`126 tok/s`)**](https://hyuangx.github.io/Pulser/webgpu/) | [**🧠 Interactive Architecture Explainer**](https://hyuangx.github.io/Pulser/explainer/) | [**⚡ Next-Gen Pulser V7 Preview (`1.37B-A0.47B`, In Training)**](#6-next-generation-preview-pulser-v7-137b-a047b) |
| :---: | :---: | :---: |

</div>

> [!IMPORTANT]
> **⚡ Next-Generation Preview · Pulser V7 (`V7-1.4B-A0.5B`) is Actively Training!**  
> Building directly on V6.1mom's zero-attention hard `0/1` ALIF & constant `188.74 MB` frozen `MoM v2`, **Pulser V7** introduces **Spike-Driven `40×384` Micro-Column Sparse FFN (`1.37B` total / `0.47B` active, `4.0×` world-knowledge shelf)** + an **Adaptive `1..24`-Loop Cortical-Hippocampal Thinking Core (`loop_emb[r]` + strictly read-only multi-hop MoM)** + **85% High-Density Serious Corpus training**. Early blind evals already show **`~1.4×–1.5×` sample efficiency** over V6.1mom and three consecutive strictly monotonic multi-loop gains **`R4 < R2 < R1`** (see [Section 6](#6-next-generation-preview-pulser-v7-137b-a047b)).

---

## 1. Architecture Overview: Pulser V6.1mom

**Pulser V6.1mom** (`523,496,683` params, `65,536` bilingual CN/EN/Code BPE vocab, Apache-2.0) eliminates Transformer Self-Attention and linear-growth KV Caches completely:

| Dimension | Standard Transformer | Pulser v5 (`v0.5.0`, 335M) | **Pulser V6.1mom (`v0.6.1`, 523.5M)** |
| :--- | :--- | :--- | :--- |
| **Sequence Mixing** | Dense $O(L^2)$ Self-Attention | 14L Hard `0/1` ALIF Columns | **18L Causal ShortConv + Hard `0/1` ALIF Columns** (`40×32=1,280` spiking neurons/layer, `~11%` firing, `~89%` strictly `0`) |
| **Working Memory** | Linear-growth KV Cache ($O(L)$) | 4-Bank Dense Fast Weights (`1.31 MB`) | **9-Bank × 32-Slot Key-Addressed Frozen `MoM v2`** (constant **`188.74 MB` $O(1)$**, `240×` v5 capacity) |
| **Anti-Interference** | Full KV Attention | Continuous single-matrix decay | **Only 2/32 slots active per token (1 shared + 1 routed Top-1); other 30 slots frozen at exact `decay=1.0`!** |
| **Fast-Weight Kernel** | FlashAttention | Shallow/serial scan | **Zero-Copy Chunkwise WY Tensor Core Delta-Rule** (contractive negative-eigenvalue Householder overwrite) |
| **Slow Knowledge (`P`)** | SwiGLU | 14L × 3584 (`193M`) | **18L × 4096 SwiGLU (`283M`) + `M_topic` Anchor + `z_copy` Anti-Ghost Lexical Copy Gate** |
| **Browser Inference** | KV grows with turn length | Python/PyTorch only | **Zero-Dependency Core WebGPU 1.0 WGSL (~329 MiB weights + 188.74 MB O(1) state, `126 tok/s` on Apple Silicon)** |

### Core Mathematical Summary (Full operator derivations in [ARCHITECTURE.md](ARCHITECTURE.md))

**1. Hard `0/1` ALIF Two-Microstep Cortical Columns** (`40 cols × 32 neurons`, local recurrent $`W^{\text{loc}}_g \in \mathbb{R}^{32\times 32}`$):

```math
\begin{aligned}
v_t^{(0)} &= \lambda_v v_{t-1} + \sqrt{1-\lambda_v}\,u_t + s_{t-1} W^{\text{loc}}, \qquad
s_t^{(m)} = \mathbf{1}\!\left[v_t^{(m)} \ge \theta_0 + \beta_a a_t^{(m-1)}\right] \in \{0, 1\} \\
o^{\text{alif}}_t &= \tanh(v_t) + \tfrac{1}{2}\!\left(s_t^{(0)} + s_t^{(1)}\right)
\end{aligned}
```

**2. Key-Addressed Decoupled Frozen `MoM v2`** (`9 Banks × 32 Slots = 188.74 MB` constant $`O(1)`$ state, contractive negative-eigenvalue Householder Delta-Rule):

```math
\begin{aligned}
M^{\text{rt}}_{t,e} &= \begin{cases}
d_t M^{\text{rt}}_{t-1, s_w} + (\eta_t g_w)\, k_t\!\left(v_t - (M^{\text{rt}}_{t-1, s_w})^\top k_t\right)^\top, & e = s_w \\
M^{\text{rt}}_{t-1, e} \;\;(\textbf{30 inactive slots frozen at } d=1.0), & e \ne s_w
\end{cases} \\
r_t &= (M^{\text{sh}}_t)^\top q_t + g_r (M^{\text{rt}}_{t, s_r})^\top q_t
\end{aligned}
```

**3. Anti-Ghost Lexical Copy Gate & Single-Pass Fused WebGPU LM-Head** ($`\nu_i = (\|E_i\|_2^2 + 10^{-6})^{-1/2}`$):

```math
z_{t,i} = \langle E_i,\, h^{\text{fin}}_t \rangle + b_{\text{out},i} + \left(g^{\text{copy}}_t \nu_i\right)\langle E_i,\, \mathrm{norm}(r^{\text{lex}}_t)\rangle
```

---

## 2. Native Browser WebGPU Inference (Zero Backend)

We built a **zero-dependency, Core WebGPU 1.0 WGSL** streaming engine ([docs/webgpu/](docs/webgpu/)) — no `shader-f16` extension required, no backend server, no WASM/CDN dependencies:

- **🚀 Live App (GitHub Pages)**: [https://hyuangx.github.io/Pulser/webgpu/](https://hyuangx.github.io/Pulser/webgpu/) (supports CORS remote weight loading with browser `Cache API` persistence AND a local folder picker for 100% offline use).
- **📦 Compact Hybrid Quantization (`329.3 MiB` across 7 shards)**:
  - 112 backbone 2D matrices in **`Q4_0`** (group=32, f16 scale via core WGSL `unpack2x16float`);
  - Tied 65,536 bilingual Embedding & LM-Head in **`Q8_0`** via core `unpack4x8snorm`, using a **single-pass fused LM-head + `z_copy` kernel** (`emb_inv_norm` in 256 KB avoids duplicating the 89 MB embedding table!);
  - All 324 sensitive tensors (ALIF bio-params, `w_loc`, LayerNorm, ShortConv, MoM routers & gates) in **exact `FP32`**;
  - Total GPU memory stays **`< 600 MB`** regardless of conversation length.
- **🔬 Verified Hardware Fidelity & Speed (Apple Silicon Metal-3, Chrome WebGPU)**:
  - **Quantization fidelity (Python CPU)**: FP32 vs Hybrid Q4_0/Q8_0 logit cosine = **`0.998936`**, exact Top-1/2/3 match;
  - **Pure-JS BPE tokenizer (`tokenizer_bpe.js`)**: **100% exact token-ID parity** with Rust `tokenizers`;
  - **WebGPU WGSL vs PyTorch**: 13/13 shaders pass with **0 validation errors**, exact Top-1 match, max Top-10 logit diff **`6.8 × 10⁻⁴`**;
  - **Measured Speed**: **`202 ms`** cache-hit load, **`100 ms`** 16-token prefill, **`126.1 tok/s`** streaming decode, with live 18-layer ALIF firing bars and 9×32 MoM slot routing visualization!

---

## 3. Complete Training Story (Full Transparency & Real Numbers)

Trained from scratch on a **single workstation GPU (`1× NVIDIA RTX PRO 5000 Blackwell 48 GB`, power-capped at `250 W`, PyTorch 2.11+cu130)**:

![Pulser V6.1mom Full 9.75B Training Curve & Pulser V7 Preview](assets/pulser_v61_training_curves.svg)

### Stage 0: Clean-Room 65,536 Bilingual Vocab & 100% Permissive Corpus
- Trained a `uint16`-aligned 65,536 BPE tokenizer (`tokenizer_65k`) covering Chinese, English, and Python with 16 dedicated special tokens.
- Built a `~35.2B`-token pool strictly vetted to **Apache-2.0 / MIT / BSD / CC-BY-SA / ODC-By** (explicitly rejecting gated `IndustryCorpus2`, GPL-3.0 `BelleGroup`, and ambiguous-license datasets; see [DATA_AND_LICENSE_AUDIT.md](DATA_AND_LICENSE_AUDIT.md)).

### Stages 1–2: WSD Constant-LR Trunk (`0 → 8.113B` tok, `123,787` steps, ~`148h`)
- Upgraded mid-run to `V6.1mom` zero-copy decoupled MoM kernels + zero-recompute chunked LM-head (`-14 GB` VRAM) + Moonlight-Muon (`~15,600 tok/s`, `~1.35B tok/day`, `BS=8 × T=2048 × GA=4 = 65,536 tok/step`, plateau `LR = 5e-4`).
- **Real Bottleneck Encountered**: Between `6.5B` and `8.11B` tokens, locked bilingual blind CE (`BI`) flattened near **`3.0744`** and Python (`Py`) stalled around **`1.7277`**. Root-cause diagnosis revealed that `47.5%` web text (`zh_fineweb_hq 25.5% + zh_fineweb_v2 5.5% + en_fineweb_edu 16.5%`) was saturating the 523M dense SwiGLU capacity with noisy web entropy while still sitting on a high constant LR.

### Stage 3: Plan-B High-Quality Cooldown Breakthrough (`8.113B → 9.751B` tok, `25,000` steps, ~`29h`)
After permanently backing up the high-LR trunk checkpoint, we performed a radical data surgery:
- **Slashed web text from `47.5%` down to `7.0%`** (`zh_fineweb_v2 = 0%`);
- Added **`4.91B` Apache-2.0 Chinese STEM/Math/Code/AI/Tech/Edu** (`BAAI/IndustryCorpus` ungated splits) + English textbooks (`Cosmopedia`) + `FineMath` + AST-verified Python + `271M` bilingual QA;
- Cosine-decayed `LR 5e-4 → 1.5e-5` over `25,000` steps (`1.64B` high-density tokens), triggering a dramatic across-the-board drop:

| Milestone | Cum. Tokens | Bilingual `BI` ↓ | `ZHw` ↓ (`Top1`) | `ZHe` ↓ | `ENe` ↓ (`Top1`) | `ENw` ↓ | Python `Py` ↓ (`BPB`) | 512-Dist Recall ↓ (`Top1` ↑) | MoM Routing (`ent`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Trunk `@1k` | `0.07B` | `5.2058` | `5.6502` | `6.4415` | `4.5599` | `4.1718` | `3.6274` | `3.9372 (38.1%)` | `31/31 (0.964)` |
| Trunk `@5k` | `0.33B` | `3.7946` | `4.1991` | `4.4473` | `3.3526` | `3.1794` | `2.3736` | `1.6066 (69.6%)` | `31/31 (0.976)` |
| Trunk `@20k` | `1.31B` | `3.3641` | `3.7483` | `3.8963` | `2.9653` | `2.8467` | `1.9776` | `0.7273 (86.7%)` | `31/31 (0.986)` |
| Trunk `@123k` | `8.06B` | `3.0799` | `3.4251` | `3.5873` | `2.6802` | `2.6269` | `1.7277` | `0.4785 (91.7%)` | `31/31 (0.978)` |
| Plan-B `@15k` | `9.10B` | `2.9989*` | `3.2642 (40.8%)` | `3.6704` | `2.5189 (47.3%)` | `2.5421` | `1.5158` | `0.3639 (94.7%)` | `31/31 (0.982)` |
| Plan-B `@20k` | `9.42B` | `2.9170*` | `3.1782 (42.1%)` | `3.5662` | `2.4454 (48.5%)` | `2.4782` | `1.4493` | `0.3727 (94.6%)` | `31/31 (0.983)` |
| **Sealed `@25k`** | **`9.751B`** | **`2.8816*`** | **`3.1452 (42.3%)`** | **`3.5213`** | **`2.4114 (49.3%)`** | **`2.4485`** | **`1.4176 (0.506)`** | **`0.3722 (94.63%)`** | **`31/31 (0.984)`** |

- **Fair Cross-Tokenizer BPB Rulers**:
  - **Python Code**: **`0.5057 BPB`** — beating 4T-token `SmolLM2-360M` (`0.5848 BPB`) by **`-0.079 BPB`** using `0.24%` of the tokens and zero attention!
  - **English Edu**: **`2.4114` (`0.7109 BPB`)** — bilingual V6.1mom surpasses 14.55B English-only sealed `Pulser v5` (`2.4443`).

### Stage 4: Refined Hybrid Bilingual SFT (`3,000` steps, `196M` tok, ~`4.0h`)
- Built `203,621` clean Apache-2.0/MIT conversations (`sft_refined_hybrid_v6.jsonl`): stripped verbose `<think>` monologues into crisp answers (84,933 rows), kept `43,562` clean step-by-step math CoT rows (`21.4%`), plus `93,857` bilingual chat/code/medical rows (`SmolTalk` Apache-2.0 + `Huatuo26M-Lite`).
- Assistant-only loss masking (`LR 3e-5` cosine, `sft_ce` converged cleanly to **`1.45–1.59`**).

---

## 4. Strengths & Honest Limitations

### ✅ Strengths
1. **True Zero-Attention, Constant $O(1)$ Memory**: `188.74 MB` state never grows with conversation length.
2. **Frozen-Slot Anti-Interference Recall**: `31/31` routed slots balanced (`ent = 0.984`), `30/31` frozen at `decay = 1.0` per step → **`94.63%`** exact recall across 512 distracting tokens.
3. **High Data Efficiency on a Single 250W GPU**: Beats 4T `SmolLM2-360M` in Python BPB and 14.55B English-only `v5` in English Edu at `9.75B` bilingual tokens.
4. **Native Edge/WebGPU Deployment**: `329 MiB` Hybrid Q4/Q8 runs at **`126 tok/s`** in standard browsers with `< 600 MB` VRAM and `6.8e-4` numerical agreement with PyTorch.
5. **100% Clean Permissive Licensing**: Apache-2.0 code and 0% GPL training data.

### ⚠️ Honest Weaknesses & Limitations
1. **Severely Compute-Constrained & Heavily Undertrained (True Potential Untapped)**: Trained entirely by an individual on **a single 250W workstation GPU** for only **`9.75B` tokens** — just **`0.24%`** of `SmolLM2-360M` (`4,000B`) and **`0.05%`** of `Qwen2.5-0.5B` (`18,000B`). Training stopped far short of a reasonable industrial token budget (`100B–1T+`) while loss was still actively falling; the released checkpoint is strictly an early compute-starved proof-of-concept whose architectural potential has **not** yet been fully realized (community scaling with larger compute is warmly welcomed!).
2. **523M Dense Capacity Ceiling**: Sharing `283M` dense SwiGLU across Chinese, English, Medical, and Python hits a clear world-knowledge ceiling compared to 3B–7B models; long-tail factual hallucinations still occur.
3. **Suboptimal Early Web Ratio**: Spending the first `8.11B` tokens on `47.5%` web text left compute efficiency on the table (directly fixed in V7's 85% serious-corpus policy).
4. **Fixed Single-Pass Depth & 2K Pretrain Window**: V6.1 runs exactly 1 forward pass per token (no adaptive test-time compute) and was pretrained at `T=2048`.
5. **Lightweight SFT Only**: V6.1 received 3,000 steps of SFT (no RLVR or tool-calling alignment yet), leaving room for stronger instruction following and refusal calibration.
6. **Dense Compute Execution**: Although `~89%` of ALIF neurons fire `0`, both PyTorch and WebGPU currently execute dense matrix math rather than event-driven sparse kernels.

---

## 5. Quickstart (WebGPU & Python CLI)

### Option 1: Zero-Install Browser WebGPU
Open **[https://hyuangx.github.io/Pulser/webgpu/](https://hyuangx.github.io/Pulser/webgpu/)** (Chrome 113+ / Edge 113+ / Safari 26+), or export & preview locally:
```bash
python3 export_v61_webgpu.py --sft-ckpt pulser_v61mom_523m_sft_fp16.pt --out-dir ./release_v061
cp tokenizer_65k/tokenizer.json ./release_v061/webgpu_bundle/
ln -sfn "$(pwd)/release_v061/webgpu_bundle" docs/webgpu/weights
python3 -m http.server 8490 --bind 127.0.0.1 --directory docs
# Visit http://127.0.0.1:8490/webgpu/
```

### Option 2: Python Streaming CLI (GPU or Pure `--cpu`)
Download weights from **[GitHub Releases `v0.6.1`](https://github.com/hyuangx/Pulser/releases/tag/v0.6.1)**:
```bash
pip install -r requirements.txt
python3 pulser_v61_infer.py --ckpt pulser_v61mom_523m_sft_fp16.pt
```

| Release Asset (`v0.6.1`, Apache-2.0) | Size | Description | SHA256 Prefix |
| :--- | :---: | :--- | :---: |
| `pulser_v61mom_523m_sft_fp16.pt` | `1003.4 MiB` | Bilingual Multi-Turn Chat SFT (Plan-B Cooldown + Multi-Turn & Identity SFT) | `16c5fa6e7593ed36` |
| `pulser_v61mom_523m_base_9p75b_fp16.pt` | `1003.4 MiB` | `9.751B` Sealed Base (`BI=2.8816`, `Py=1.4176`, `DistRep=94.63%`) | `99d81ea7ebcc170d` |
| `webgpu_bundle` (7 shards + `manifest.json`) | `329.3 MiB` | Native Browser WebGPU (Hybrid Q4_0/Q8_0/FP32, cos=`0.9989`) | See `manifest.json` |

---

## 6. Next-Generation Preview: Pulser V7 (`1.37B-A0.47B`)

**Pulser V7 (`V7-1.4B-A0.5B`)** is already actively training on RTX PRO 5000 Blackwell, directly addressing every bottleneck uncovered in V6.1:

1. **Spike-Driven Micro-Column Sparse FFN (`40 × 384 top-6 + d_shared=1024`)**: 1-to-1 biologically coupled to the 40 hard `0/1` ALIF cortical columns via native Blackwell `torch._grouped_mm` — scaling total knowledge capacity to **`1.37B` (`4.0×` V6.1 FFN)** while *reducing* active 1-pass params to **`0.47B`**!
2. **Adaptive `1..24`-Loop Cortical-Hippocampal Thinking Core (`L6..L11`)**: Features zero-init hop embeddings `loop_emb[r]`, contractive damped residual refinement, loop-local ALIF refractory steps, strictly read-only multi-hop MoM queries (`decay=1.0, eta=0.0`, preserving **FP32 `train === stream < 1.4e-6`**), and self-supervised convergence early exit (`halt_head`).
3. **85% High-Density Serious Corpus Policy**: Applying our Plan-B lesson from day one (`85%` STEM/Math/Code/Textbooks/Wiki/Medical + `15%` high-score web anchor, `zh_fineweb_v2 = 0%`) alongside strong adaptive multi-loop sampling (`E[R] = 2.25`).
4. **Early Verified Telemetry (`0.36B` tok, steady `~7,700 tok/s`)**:
   - At `0.328B` tokens, V7 reaches **`BI = 3.6687*`** vs V6.1mom's `3.7946` (`-0.126 nats` ahead, nearly matching V6.1 at `0.459B` — **`~1.4×–1.5×` sample efficiency**);
   - Already demonstrating consecutive strict monotonic multi-loop reasoning gains (**`R4 < R2 < R1`**) at steps 4,500 and 5,000!

---

## 7. Author, License & Citation

- **Author**: Huang Liang (`15201920@qq.com`)
- **License**: All original code is released under **[Apache License 2.0](LICENSE)**. See [DATA_AND_LICENSE_AUDIT.md](DATA_AND_LICENSE_AUDIT.md) and [NOTICE](NOTICE) for full dataset provenance.

### Citation
If you use **Pulser** (`v5`, `V6.1mom`, or `V7`) in your research or projects, please cite this repository (also available via GitHub's **"Cite this repository"** button / [CITATION.cff](CITATION.cff)):

```bibtex
@software{huang2027pulser,
  author  = {Huang, Liang},
  title   = {Pulser: Zero-Attention Bilingual Spiking LLM with Key-Addressed Frozen Mixture-of-Memories and Native WebGPU Inference},
  version = {0.6.1},
  year    = {2027},
  month   = jan,
  url     = {https://github.com/hyuangx/Pulser},
  note    = {Contact: 15201920@qq.com; Live Demo: https://hyuangx.github.io/Pulser/}
}
```
