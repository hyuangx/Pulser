# Pulser Architecture & Mathematical Principles

**[English](ARCHITECTURE.md) | [中文架构与原理详解](ARCHITECTURE_zh.md) | [README](README.md)**

This document provides a complete technical and mathematical breakdown of the **Pulser** mechanism as implemented in **E2-MP Spiking v5** (`335,446,819` parameters).

---

## 1. Design Philosophy: `P` (Slow Cortex) + `M` (Fast Hebbian Synapses)

Standard **Transformer** language models store working context by caching every past token's key and value vectors (**KV Cache**, $O(L)$ memory) and attending over all of them at every step ($O(L^2)$ compute during prefill, $O(L)$ memory bandwidth per decode token).

**Pulser** replaces Self-Attention entirely with a biologically inspired **dual-memory division of labor**:
1. **Slow Weights `P` (`~272.5M` backbone + `62.9M` tied embedding)**:
   - **Hard `0/1` ALIF Cortical Columns** handle temporal integration, local micro-circuit recurrence, and sparse binary signal routing.
   - **SwiGLU Feed-Forward Networks** (`14×`, `1280 → 3584 → 1280`, `~193M` params) store compressed long-term world knowledge and syntax.
2. **Fast Weights `M` (`327,680` dynamic synapses = `1.31 MB` constant $O(1)$ state)**:
   - **4-Bank Multi-Timescale Delta-Rule Memory** updates synaptic matrices online token-by-token, enabling exact associative binding, multi-hop recall, and **in-place factual overwrite** without growing memory.

---

## 2. Parameter Ledger (`335,446,819` Params)

| Component | Configuration | Parameters | Share |
| :--- | :--- | :---: | :---: |
| Shared Embedding / LM-Head | `49,152 × 1,280` + `out_bias` | `62.96M` | `18.8%` |
| 14× Hard `0/1` ALIF Cortical Columns | `40 cols × 32 neurons`, `W_loc[40, 32, 32]`, `w_in`, `w_out` | `~47.0M` | `14.0%` |
| 14× SwiGLU Slow Knowledge Store (`P`) | `1280 → 3584 → 1280` (`w12`, `w3`, `LN`) | `~192.8M` | `57.5%` |
| 4-Bank Delta-Rule Fast Memory Projections | `L3, L6, L9, L12`, `H=20, K=64, V=64` | `~26.2M` | `7.8%` |
| Global Topic Anchor (`M_topic`) + `z_copy` Gate | `L4, L7, L10, L13` + copy MLP | `~6.5M` | `1.9%` |
| **Total** | **14 layers, 0 Self-Attention** | **`335,446,819`** | **`100%`** |

---

## 3. Hard `0/1` ALIF Cortical Columns (`e2mp_v4_model.py`, `e2mp_v4_kernels.py`)

Each layer partitions `d_model = 1,280` into **`G = 40` cortical columns × `C = 32` neurons** (`17,920` spiking neurons across 14 layers). Every token advances **2 biological microsteps** ($m \in \{1, 2\}$) inside each column with local `32×32` recurrent synapses $W_{\text{loc}}[g] \in \mathbb{R}^{32 \times 32}$ held strictly in GPU registers/SRAM:

$$
\begin{aligned}
u_t &= W_{\text{in}}\,\text{LN}(h_t) + e^{\text{topic}}_t \\
v_{t}^{(m)} &= \lambda_v v_{t}^{(m-1)} + (1 - \lambda_v)\left(u_t + s_{t}^{(m-1)} W_{\text{loc}}\right) \\
\theta_{t}^{(m)} &= \theta_0 + \beta_a\, a_{t}^{(m-1)} \\
s_{t}^{(m)} &= \mathbf{1}\!\left[v_{t}^{(m)} \ge \theta_{t}^{(m)}\right] \in \{0, 1\} \quad \text{(strict binary spike!)} \\
v_{t}^{(m)} &\leftarrow v_{t}^{(m)} - s_{t}^{(m)} \theta_{t}^{(m)} \quad \text{(soft membrane reset)} \\
a_{t}^{(m)} &= \lambda_a a_{t}^{(m-1)} + s_{t}^{(m)} \quad \text{(firing-rate adaptation)}
\end{aligned}
$$

- **Multi-Timescale Layer Hierarchy**: Membrane decay logits increase monotonically across layers `L0 → L13` (`decay_lo: -0.8 → 3.6`, `decay_hi: 1.2 → 5.8`), allowing lower layers to track local syntax/punctuation while upper layers track discourse structure.
- **Exact Fast-Sigmoid Surrogate-Gradient BPTT**: Forward pass uses strict hard `0/1` Heaviside spikes; backward pass uses the smooth surrogate derivative $\frac{\partial s}{\partial v} = \frac{1}{(1 + \gamma |v - \theta|)^2}$ fused directly inside the reverse Triton scan.
- **Homeostasis Regularization**: Adding $0.10 \sum_{l=0}^{13} (\bar{s}_l - 0.145)^2$ stabilizes firing rates at **`13.8%–16.8%`** across all 14 layers (zero dead layers, zero saturated layers, **`~85.5%` exact binary zeros** at every step — creating future headroom for sparse C++/CUDA inference acceleration).

---

## 4. 4-Bank Multi-Timescale Delta-Rule Fast-Weight Memory `M` (`e2mp_v5_model.py`)

Attached at layers **`L3, L6, L9, L12`**, each bank maintains `H = 20` independent associative memory matrices $M_{b,h} \in \mathbb{R}^{64 \times 64}$:

- **Constant $O(1)$ State Footprint**:
  $$4 \text{ banks} \times 20 \text{ heads} \times 64 \times 64 \times 4\text{ bytes (FP32)} = 1,310,720\text{ bytes} = \mathbf{1.31\text{ MB}}$$
  This footprint is **strictly invariant** whether the conversation is 50 tokens or 50,000 tokens long.

- **Error-Correcting Delta-Rule Update**:
  For each token $t$, keys use the previous normalized hidden state $k_t = \widehat{W_k h^{\text{norm}}_{t-1}}$ (preventing trivial self-retrieval), queries use the current state $q_t = \widehat{W_q h^{\text{norm}}_t}$, and per-head decay $d_t \in (0.82, 0.9998)$ and write rate $\eta_t \in (0, 0.95)$ are dynamically gated:
  $$
  \begin{aligned}
  v^{\text{old}}_t &= M_{t-1}\, k_t \\
  M_t &= d_t\, M_{t-1} + \eta_t\, (v_t - v^{\text{old}}_t)\, k_t^\top \\
  r_t &= M_t\, q_t
  \end{aligned}
  $$
  **Why Delta Rule instead of additive linear attention?**  
  In additive linear attention ($M_t = d_t M_{t-1} + v_t k_t^\top$), updating an existing key (`project code: DELTA-9 → OMEGA-4`) superposes both values and causes interference. The Delta Rule first **reads out and subtracts** $v^{\text{old}}_t = M_{t-1} k_t$ before writing $v_t$, enabling clean **in-place memory overwrite** (verified at `100%` `2/2` on Dim 5 and clean Turn-4 overwrite in Axis 5).

- **Multi-Timescale Bank Specialization**:
  - **Bank 0 (`L3`)**: `decay_lo=1.0, decay_hi=3.5` — fast local clause/phrase binding.
  - **Bank 1 (`L6`)**: `decay_lo=1.8, decay_hi=4.5` — paragraph-scale entity-attribute binding.
  - **Bank 2 (`L9`)**: `decay_lo=2.4, decay_hi=5.2` — cross-turn relational reasoning.
  - **Bank 3 (`L12`, `lexical_mode=True`)**: `decay_lo=2.8, decay_hi=5.6` (slowest heads up to `d = 0.9998`, half-life `~3,500` tokens) — stores values directly in **normalized token-embedding space** (`norm(emb_t) + W_v_res h_t`) to power direct lexical recall.

---

## 5. Global Topic Anchor (`M_topic`) & Direct Lexical Copy (`z_copy`)

1. **Global Salience Topic Anchor (`M_topic`)**:
   A lightweight causal salience gate $\alpha_t = \sigma(w_{\text{sal}}^\top e_t)$ maintains an $O(1)$ running weighted average of past token embeddings:
   $$\text{topic}_{t-1} = \frac{\sum_{j < t} \alpha_j e_j}{\sum_{j < t} \alpha_j + \epsilon}$$
   projected and injected into ALIF columns at layers `L4, L7, L10, L13` to preserve long-range topical coherence.
2. **Anti-Ghost Direct Lexical Copy (`z_copy`)**:
   Bank 3's readout $r_{\text{lex}}$ lives directly in embedding space and adds a gated cosine-similarity logit boost to the main LM head:
   $$z_{\text{copy}} = \text{softplus}(\gamma_{\text{copy}}) \cdot \sigma\!\left(\text{MLP}([h_{\text{fin}}, \|r_{\text{lex}}\|_{\text{rms}}])\right) \cdot \left(\hat{E}\,\hat{r}_{\text{lex}}\right)$$
   $$\text{logits}_t = z_{\text{main}, t} + z_{\text{copy}, t}$$
   This gate fires selectively when rare proper nouns, codes (`OMEGA-4`), or unseen multi-hop entities (`Dr. Sato`, `Tromso`) must be recalled verbatim, driving Pulser's strong blind multi-hop performance (`mhCE = 0.75, EM = 47.0%`).

---

## 6. Whole-Sequence Fused Triton Kernels & Exact Equivalence

A naive PyTorch loop over `T = 2048` tokens launches thousands of tiny kernels and runs `< 500 tok/s`. Pulser fuses both the **ALIF cortical-column scan** (`_alif_col_scan_fwd/bwd_kernel`) and the **Delta-Rule fast-weight scan** (`_delta_mem_fwd/bwd_kernel`) into single whole-sequence Triton kernels:
- Each thread block holds an entire `32×32` `W_loc` matrix or `64×64` `M_h` head in SRAM/registers across all `T` steps.
- Backward BPTT checkpoints `M` every `chk = 8` steps (`m_chk`) to trade negligible recompute for tiny VRAM usage (`~26,200 tok/s` on 1× RTX PRO 5000 Blackwell).
- **Exact Train-vs-Stream Equivalence**: In FP32, `forward_seq(x)` and token-by-token `step_infer(state, x_t)` match to `< 1e-5` max absolute logit difference (verifiable in 5 seconds via `python3 quick_demo_train.py`).

---

## 7. Key Post-Training Insight: Zero-Bleed Single-Dialogue SFT

For Transformers, packing multiple unrelated SFT conversations into one `2048`-token sequence with block-diagonal attention masks cleanly isolates conversations.  
For **Pulser** (and any recurrent/fast-weight architecture with slow-decay heads), **naive cross-dialogue packing without resetting `M` leaks fast-weight state from Conversation $i$ into Conversation $i+1$**, causing cross-topic bleed and degradation during longer SFT.

Our solution (`e2mp_v5_build_sft_v2_corpus.py` + `e2mp_v5_train_sft_v2.py`):
- **One independent dialogue per training row** (`<= 1024` tokens, right-padded with loss mask `= 0` on prompt and pad tokens), so every conversation starts cleanly from **`M_0 = 0`**.
- **Result**: Eliminated cross-dialogue bleed completely (`eduCE` held rock-solid at `2.5436 / 48.8%` through 5,000 steps, out-of-template tool calling jumped `0/5 → 5/5`, and unseen Python coding jumped `0/6 → 3/6`).
