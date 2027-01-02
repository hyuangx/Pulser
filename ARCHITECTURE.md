# Pulser V6.1mom & V7 Architecture & Mathematical Formulation

**[English](ARCHITECTURE.md) | [中文架构与数学原理](ARCHITECTURE_zh.md) | [README](README.md) | [Reproduce Guide](REPRODUCE.md) | [🚀 Live WebGPU Demo](https://hyuangx.github.io/Pulser/webgpu/)**

This document gives the **exact operator-by-operator mathematical formulation** of **Pulser V6.1mom (`523,496,683` params, open-sourced with native WebGPU)** — matching `pulser_v6_model.py`, `pulser_v6_mom.py`, `e2mp_v4_model.py`, and `docs/webgpu/pulser_v61_engine.js` line-for-line — together with the next-generation **Pulser V7 (`1.37B-A0.47B`)** equations.

---

## 1. Design Philosophy: Zero Attention, Dual Memory & Constant $O(1)$ State

Standard Transformers store working context in a KV Cache that grows linearly with sequence length $L$ ($O(L)$ memory, $O(L^2)$ prefill compute). **Pulser** eliminates Self-Attention and KV Caches completely via a biologically motivated **three-part division of labor**:

1. **Hard `0/1` ALIF Cortical Columns (Temporal Integration & Sparse Local Micro-Circuits)**: `18` layers × `40` columns × `32` neurons (`23,040` independent binary spiking neurons), advancing 2 biological microsteps per token with `~89%` exact binary zeros.
2. **Key-Addressed Frozen Mixture-of-Memories `MoM v2` (Constant `188.74 MB` $O(1)$ Episodic & Working Memory)**: `9` banks attached at every odd layer (`L1, L3, ..., L17`), each holding `1` always-on shared slot + `31` routed episodic slots; each token touches only 2 slots while the other 30 slots remain **strictly frozen (`decay = 1.0`, zero compute, zero forgetting)**.
3. **Slow-Weight Knowledge Store `P` (`18×` full-width SwiGLU, `283.1M` params)** + **Global Salience Topic Anchor (`M_topic`)** + **Anti-Ghost Lexical Copy Gate (`z_copy`)**.

---

## 2. Parameter Ledger (`523,496,683` Params)

| Component | Exact Specification | Parameters | Share |
| :--- | :--- | :---: | :---: |
| Tied Bilingual Embedding / LM-Head | `65,536 × 1,280` + `out_bias[65,536]` (`uint16`-aligned) | `83.95M` | `16.0%` |
| 18L Causal ShortConv + Hard `0/1` ALIF Columns | `40 cols × 32 neurons`, `W_loc[40,32,32]`, `w_in`, `out_proj`, 4 bio vectors | `60.03M` | `11.5%` |
| 18L SwiGLU Slow Knowledge Store (`P`) | `1280 → 4096 → 1280` (`w12[8192,1280]`, `w3[1280,4096]`, `LN`) | `283.16M` | `54.1%` |
| 9-Bank Key-Addressed Frozen `MoM v2` | `L1,L3,L5,L7,L9,L11,L13,L15,L17`, `H=20, K=128, V=64`, `1+31` slots | `89.64M` | `17.1%` |
| Topic Anchor `M_topic` + Copy Gate `z_copy` | Injected at `L3, L7, L11, L15` + 2-layer `1281 → 128 → 1` MLP | `6.72M` | `1.3%` |
| **Total** | **18 layers, 0 Self-Attention, Constant `188.74 MB` $O(1)$ State** | **`523,496,683`** | **`100%`** |

---

## 3. Exact Module-by-Module Equations

Given input token $`x_t \in \{0,\dots,65535\}`$, let $`e_t = E[x_t] \in \mathbb{R}^{1280}`$ and $`h_t^{(0)} = e_t`$. Define $`L_2`$ normalization as:

```math
\mathrm{norm}(u) = \frac{u}{\sqrt{\|u\|_2^2 + \varepsilon}}, \quad \varepsilon = 10^{-6}
```

### 3.1 Global Salience Topic Anchor (`M_topic`)
A causal salience-weighted running centroid $`m^{\text{topic}}_{t-1}`$ provides long-horizon topic conditioning without leaking token $`t`$:

```math
\begin{aligned}
\alpha_t &= \sigma\!\left(w_{\text{sal}}^\top e_t + b_{\text{sal}}\right), \qquad
m^{\text{topic}}_{t-1} = \frac{N_{t-1}}{\max(D_{t-1}, 10^{-4})} \\
N_t &= N_{t-1} + \alpha_t e_t, \qquad D_t = D_{t-1} + \alpha_t
\end{aligned}
```

Injected into ALIF drive at layers $`l \in \{3, 7, 11, 15\}`$ via $`e^{\text{topic}}_{t,l} = W^{\text{top}}_l m^{\text{topic}}_{t-1}`$.

### 3.2 Depthwise Causal ShortConv1d ($`k = 4`$)
Applied before every ALIF layer and after every MoM $`(k, q, v)`$ linear projection using an $`O(1)`$ 3-step ring buffer $`[x_{t-3}, x_{t-2}, x_{t-1}]`$:

```math
y_{t,c} = \mathrm{SiLU}\!\left(\sum_{j=0}^{3} w_{c,j}\, x_{t-3+j, c} + b_c\right), \qquad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}}
```

### 3.3 Hard `0/1` ALIF Cortical Columns (2 Biological Microsteps / Token)
Each layer partitions `d_model = 1280` into $`G = 40`$ columns × $`C = 32`$ independent neurons. With $`h^{\text{conv}}_t = \mathrm{ShortConv}_l(h_t)`$:

```math
\begin{aligned}
\tilde{u}_t &= W_{\text{in}}\mathrm{LN}_{\text{in}}(h^{\text{conv}}_t) + b_{\text{in}} + \mathbf{1}_{l \in \{3,7,11,15\}}\, e^{\text{topic}}_{t,l} \\
u_t &= \mathrm{LN}_{\text{no-affine}}(\tilde{u}_t) \in \mathbb{R}^{40 \times 32}
\end{aligned}
```

Per-neuron biological time constants (increasing monotonically from `L0` to `L17`):

```math
\lambda_v = \sigma(d_v), \quad \kappa_v = \sqrt{1 - \lambda_v}, \quad \lambda_a = \sigma(d_a), \quad \beta_a = \mathrm{softplus}(b_a), \quad \theta_0 = \mathrm{softplus}(\tau_0)
```

Within each cortical column $`g \in \{0,\dots,39\}`$ with local lateral recurrent matrix $`W^{\text{loc}}_g \in \mathbb{R}^{32 \times 32}`$, two biological microsteps execute per token:

```math
\begin{aligned}
&\textbf{Microstep 0:} & v_t^{(0)} &= \lambda_v v_{t-1} + \kappa_v u_t + s_{t-1} W^{\text{loc}}, & \theta_t^{(0)} &= \theta_0 + \beta_a a_{t-1} \\
& & s_t^{(0)} &= \mathbf{1}\!\left[v_t^{(0)} - \theta_t^{(0)} \ge 0\right] \in \{0, 1\}, & \tilde{v}_t^{(0)} &= v_t^{(0)} - \theta_t^{(0)} s_t^{(0)}, & a_t^{(0)} &= \lambda_a a_{t-1} + (1 - \lambda_a) s_t^{(0)} \\
&\textbf{Microstep 1:} & v_t^{(1)} &= \lambda_v \tilde{v}_t^{(0)} + s_t^{(0)} W^{\text{loc}}, & \theta_t^{(1)} &= \theta_0 + \beta_a a_t^{(0)} \\
& & s_t^{(1)} &= \mathbf{1}\!\left[v_t^{(1)} - \theta_t^{(1)} \ge 0\right] \in \{0, 1\}, & v_t &= v_t^{(1)} - \theta_t^{(1)} s_t^{(1)}, & a_t &= \lambda_a a_t^{(0)} + (1 - \lambda_a) s_t^{(1)}
\end{aligned}
```

Firing rate and residual output:

```math
r^{\text{spike}}_t = \frac{1}{2}\!\left(s_t^{(0)} + s_t^{(1)}\right), \qquad o^{\text{alif}}_t = \tanh(v_t) + r^{\text{spike}}_t, \qquad h_t \leftarrow h_t + W_{\text{out}}\mathrm{LN}_{\text{out}}(o^{\text{alif}}_t)
```

- **Fast-Sigmoid Surrogate BPTT**: Forward pass uses exact hard `0/1` spikes; backward pass uses $`\frac{\partial s}{\partial v} = (1 + 10|v - \theta|)^{-2}`$ fused inside the reverse Triton scan.
- **Homeostasis Regularizer**: $`\mathcal{L}_{\text{hom}} = \frac{0.10}{L}\sum_l (\bar{r}^{\text{spike}}_l - r^{\ast})^2`$ anchors firing rates around `~11%–14%` (`~86%–89%` exact binary zeros).

---

### 3.4 Key-Addressed Frozen Mixture-of-Memories `MoM v2`

Attached at all 9 odd layers $`l \in \{1, 3, 5, 7, 9, 11, 13, 15, 17\}`$, each bank holds $`H = 20`$ heads ($`K = 128, V = 64`$) with `1` always-on shared slot $`M^{\text{sh}}_{b,h} \in \mathbb{R}^{128 \times 64}`$ + $`E = 31`$ routed episodic slots $`M^{\text{rt}}_{b,e,h} \in \mathbb{R}^{128 \times 64}`$.

#### Constant $`O(1)`$ Fast-Weight Memory Footprint

```math
9\text{ Banks} \times 32\text{ Slots} \times 20\text{ Heads} \times 128 \times 64 \times 4\text{ bytes (FP32)} = 188{,}743{,}680\text{ bytes} = \mathbf{188.74\text{ MB}}
```

#### Key/Query/Value & Contractive Negative-Eigenvalue Gates
With $`\bar{h}_t = \mathrm{LN}_h(h_t)`$, write keys come from the **previous** step $`\bar{h}_{t-1}`$ (preventing trivial self-retrieval):

```math
\begin{aligned}
k_t &= \mathrm{norm}\!\left(\mathrm{ShortConv}_k(W_k \bar{h}_{t-1})\right) \in \mathbb{R}^{20 \times 128}, \qquad
q_t = \mathrm{norm}\!\left(\mathrm{ShortConv}_q(W_q \bar{h}_t)\right) \in \mathbb{R}^{20 \times 128} \\
v_t &= \begin{cases}
\mathrm{ShortConv}_v(W_v \bar{h}_t), & b < 8 \text{ (semantic banks)} \\
\mathrm{norm}(e_t) + W_{v,\text{res}}\bar{h}_t, & b = 8 \text{ (final lexical bank)}
\end{cases}
\end{aligned}
```

Per-head decay and Householder write step guarantee strict contractivity ($`|\lambda| < 1`$ with eigenvalues spanning $`(-0.95 d_t, +d_t)`$):

```math
\begin{aligned}
[g^{\text{dec}}_t,\, g^{\beta}_t] &= W_{\text{gates}}\bar{h}_t + b_{\text{gates}} \in \mathbb{R}^{40} \\
d_t &= 0.80 + 0.19995\,\sigma(g^{\text{dec}}_t) \in (0.80,\, 0.99995) \quad (\text{half-life up to } \sim 14{,}000\text{ tokens}) \\
\beta_t &= 1.95\,\sigma(g^{\beta}_t) \in (0,\, 1.95), \qquad \eta_t = d_t \beta_t
\end{aligned}
```

#### 1) Always-On Shared Working Slot (Slot 0)

```math
\begin{aligned}
v^{\text{old}}_t &= (M^{\text{sh}}_{t-1})^\top k_t \\
M^{\text{sh}}_t &= d_t M^{\text{sh}}_{t-1} + \eta_t\, k_t (v_t - v^{\text{old}}_t)^\top = d_t M^{\text{sh}}_{t-1}\!\left(I - \beta_t k_t k_t^\top\right) + \eta_t k_t v_t^\top \\
r^{\text{sh}}_t &= (M^{\text{sh}}_t)^\top q_t
\end{aligned}
```

#### 2) Key-Addressed Decoupled Write/Read & 30-Slot Zero-Decay Freeze (Slots 1..31)
Write routing uses key context $`\bar{h}_{t-1}`$; read routing uses query context $`\bar{h}_t`$:

```math
\begin{aligned}
s_w &= \arg\max_{e \in \{0,\dots,30\}} \sigma(W_{\text{rt}} \bar{h}_{t-1})_e, \qquad g_w = \max_e \sigma(W_{\text{rt}} \bar{h}_{t-1})_e \\
s_r &= \arg\max_{e \in \{0,\dots,30\}} \sigma(W_{\text{rt}} \bar{h}_t)_e, \qquad g_r = \max_e \sigma(W_{\text{rt}} \bar{h}_t)_e
\end{aligned}
```

**Frozen-Slot State Transition**:

```math
M^{\text{rt}}_{t,e} = \begin{cases}
d_t M^{\text{rt}}_{t-1, s_w} + (\eta_t g_w)\, k_t\!\left(v_t - (M^{\text{rt}}_{t-1, s_w})^\top k_t\right)^\top, & e = s_w \\
M^{\text{rt}}_{t-1, e} \quad \textbf{(zero compute, exact } d = 1.0 \textbf{ freeze!)}, & e \ne s_w
\end{cases}
```

Read-after-write output:

```math
r^{\text{rt}}_t = g_r \cdot (M^{\text{rt}}_{t, s_r})^\top q_t, \qquad r^{\text{total}}_t = r^{\text{sh}}_t + r^{\text{rt}}_t, \qquad h_t \leftarrow h_t + W_{\text{out,m}}\mathrm{LN}_{\text{out,m}}(r^{\text{total}}_t)
```

#### 3) Chunkwise Parallel WY Tensor Core Kernel (Training)
During training, tokens are GPU radix-sorted chronologically into variable-length `(batch, slot)` streams and chunked ($`C = 32`$). Letting $`g_i = \sum_{u \le i}\ln d_u`$, strictly lower-triangular $`L_{ij} = \mathbf{1}_{i > j}\, \beta_i e^{g_i - g_j}\langle k_i, k_j\rangle`$, and $`A = (I + L)^{-1}`$:

```math
W_{\text{blk}} = A\,(\beta \gamma \odot K_{\text{blk}}), \qquad U_{\text{blk}} = A\,(\eta \odot V_{\text{blk}})
```

Inter-chunk state recurrence $`S_{c+1} = \gamma_{\text{end}} S_c + \tilde{K}_c^\top(U_c - W_c S_c)`$ and zero-copy decoupled reads run purely as Tensor Core GEMMs, matching streaming inference to **`< 2 × 10⁻⁶`** in FP32!

---

### 3.5 SwiGLU Slow Knowledge, Anti-Ghost Copy Gate `z_copy` & Fused WebGPU LM-Head
Every layer ends with full-width SwiGLU:

```math
[a_t, b_t] = W_{12}\mathrm{LN}_{\text{ffn}}(h_t), \qquad h_t \leftarrow h_t + W_3\!\left(\mathrm{SiLU}(a_t) \odot b_t\right)
```

After Layer 17, using final lexical bank readout $`r^{\text{lex}}_t`$ and $`h^{\text{fin}}_t = \mathrm{LN}_{\text{final}}(h_t^{(18)})`$:

```math
\begin{aligned}
\rho_t &= \sqrt{\frac{1}{1280}\sum_{i=1}^{1280} (r^{\text{lex}}_{t,i})^2 + 10^{-6}}, \qquad
g^{\text{copy}}_t = \mathrm{softplus}(c_{\text{scale}})\,\sigma\!\left(\mathrm{MLP}_{\text{copy}}\!\left([h^{\text{fin}}_t;\,\rho_t]\right)\right) \\
z_t &= E\, h^{\text{fin}}_t + b_{\text{out}} + g^{\text{copy}}_t \cdot \widehat{E}\,\mathrm{norm}(r^{\text{lex}}_t) \in \mathbb{R}^{65536}
\end{aligned}
```

**Single-Pass WebGPU Identity (saves 89 MB VRAM & bandwidth)**: precomputing $`\nu_i = (\|E_i\|_2^2 + 10^{-6})^{-1/2}`$ (`256 KB` FP32):

```math
z_{t,i} = \langle E_i,\, h^{\text{fin}}_t \rangle + b_{\text{out},i} + \left(g^{\text{copy}}_t \nu_i\right) \langle E_i,\, \mathrm{norm}(r^{\text{lex}}_t)\rangle
```

Our `lm_head_q8_fused` WGSL shader computes both semantic and lexical copy logits in **one single pass** over the `Q8_0` embedding table!

---

## 4. Next-Generation Preview: Pulser V7 (`1.37B-A0.47B`) Mathematical Upgrades

Currently training on RTX PRO 5000 Blackwell, **Pulser V7** upgrades V6.1mom with two major equations:

1. **Spike-Driven Micro-Column Sparse FFN (`40 × 384 top-6 + d_shared=1024`, 1-to-1 coupled to ALIF column firing density $`c_t \in [0, 1]^{40}`$)**:

   ```math
   \begin{aligned}
   \ell^{\text{ffn}}_t &= W_{\text{rt,ffn}}\mathrm{LN}(h_t) + c_t \odot \mathrm{softplus}(g_{\text{spike}}), \qquad
   \mathcal{I}_t = \mathrm{TopK}_6\!\left(\sigma(\ell^{\text{ffn}}_t)\right) \\
   y_t &= \mathrm{SwiGLU}_{\text{sh}}(h_t) + \sum_{k \in \mathcal{I}_t} \sigma(\ell^{\text{ffn}}_{t,k})\,\mathrm{SwiGLU}_k(h_t)
   \end{aligned}
   ```

2. **Adaptive `1..24`-Loop Thinking Core (`L6..L11` + zero-init hop embedding $`p_r = E_{\mathrm{loop}}[r]`$ + contractive damped residual + strictly read-only multi-hop MoM)**:

   ```math
   \begin{aligned}
   h^{(r)}_{\text{in}} &= (1 - \alpha) h^{(r-1)} + \alpha x_{\text{anchor}} + p_r, \qquad \alpha = \sigma(g_{\text{inj}}) \\
   h^{(r)} &= h^{(r-1)} + \gamma_{\text{step}} \odot \mathrm{LN}_{\text{loop}}\!\left(\mathcal{F}^{\text{readonly}}_{\text{core}}(h^{(r)}_{\text{in}},\, \mathcal{M}_0) - h^{(r)}_{\text{in}}\right)
   \end{aligned}
   ```

   Pass 0 writes MoM banks once ($`\mathcal{M}_0`$); all thinking hops $`r \ge 1`$ perform strictly read-only multi-hop recall (`decay = 1.0, eta = 0.0`), preserving **exact FP32 `train === stream < 1.4 × 10⁻⁶`** across arbitrary loop depths while a self-supervised convergence `halt_head` enables adaptive per-token early exit!
