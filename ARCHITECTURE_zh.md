# Pulser V6.1mom & V7 架构原理与完整数学表示

**[English](ARCHITECTURE.md) | [中文](ARCHITECTURE_zh.md) | [README](README_zh.md) | [复现与运行指南](REPRODUCE_zh.md) | [🚀 WebGPU 实时体验](https://hyuangx.github.io/Pulser/webgpu/)**

本文档给出 **Pulser V6.1mom（`523,496,683` 参数，已开源并上线 WebGPU）** 的**逐算子严格数学表示**（与 `pulser_v6_model.py`、`pulser_v6_mom.py`、`e2mp_v4_model.py` 及 `pulser_v61_engine.js` WGSL 核 100% 对应），并附 **Pulser v5 → V6.1mom → V7（`1.37B-A0.47B`）** 三代演进公式对照。

---

## 1. 设计哲学：零注意力、双记忆分工与恒定 $O(1)$ 状态

标准 Transformer 将工作记忆存放在随序列长度 $L$ 线性膨胀的 KV Cache 中（显存 $O(L)$、预填充算力 $O(L^2)$）。**Pulser** 彻底取消 Self-Attention 与 KV Cache，采用类脑**三层分工**：

1. **硬 `0/1` ALIF 脉冲皮层柱（时间整合与稀疏局部微环路）**：18 层 × 40 个皮层柱 × 32 个神经元（共 `23,040` 个独立脉冲神经元），每 token 执行 2 个生物微步，约 `89%` 神经元严格输出 `0`。
2. **键寻址稀疏冻结混合快权重 `MoM v2`（恒定 `188.74 MB` $O(1)$ 情景/工作记忆）**：9 个记忆体（挂于全部奇数层 `L1, L3, ..., L17`），每个记忆体含 `1` 个常驻共享工作槽 + `31` 个路由情景槽；每步仅读写 2 个槽，其余 30 个槽原地零衰减冻结（`decay = 1.0`）。
3. **慢权重世界知识库 `P`（18 层全宽 SwiGLU，`283.1M` 参数）** + **全局显著性话题场 `M_topic`** + **防幻影词级直拷门 `z_copy`**。

---

## 2. Pulser V6.1mom 参数账本（`523,496,683` 参数）

| 模块 | 精确规格 | 参数量 | 占比 |
| :--- | :--- | :---: | :---: |
| 共享双语词表 Embedding / LM-Head | `65,536 × 1,280` + `out_bias[65,536]`（`uint16` 对齐） | `83.95M` | `16.0%` |
| 18 层 Causal ShortConv + 硬 `0/1` ALIF 皮层柱 | `40 柱 × 32 神经元`、`W_loc[40,32,32]`、`w_in`、`out_proj`、4 组生物参数 | `60.03M` | `11.5%` |
| 18 层 SwiGLU 慢权重知识库 (`P`) | `1280 → 4096 → 1280`（`w12[8192,1280]`、`w3[1280,4096]`、`LN`） | `283.16M` | `54.1%` |
| 9-Bank 键寻址稀疏 `MoM v2` 投影与路由 | `L1,L3,L5,L7,L9,L11,L13,L15,L17`，`H=20, K=128, V=64`，`1+31` 槽 | `89.64M` | `17.1%` |
| 全局话题锚点 `M_topic` + 词级直拷门 `z_copy` | 注入 `L3, L7, L11, L15` + 2 层 `1281 → 128 → 1` 门控 MLP | `6.72M` | `1.3%` |
| **总计** | **18 层，零 Self-Attention，恒定 `188.74 MB` $O(1)$ 状态** | **`523,496,683`** | **`100%`** |

---

## 3. 逐模块完整数学推导（与代码 1:1 严格一致）

记输入 token $`x_t \in \{0, \dots, 65535\}`$，初始词向量 $`e_t = E[x_t] \in \mathbb{R}^{1280}`$，初始隐状态 $`h_t^{(0)} = e_t`$。向量 $`L_2`$ 归一化定义为：

```math
\mathrm{norm}(u) = \frac{u}{\sqrt{\|u\|_2^2 + \varepsilon}}, \quad \varepsilon = 10^{-6}
```

### 3.1 全局显著性话题锚点（`M_topic`）
每步计算词级显著性权重 $`\alpha_t \in (0, 1)`$，维护严格因果的历史话题重心 $`m^{\text{topic}}_{t-1}`$（避免泄漏当前 token）：

```math
\begin{aligned}
\alpha_t &= \sigma\!\left(w_{\text{sal}}^\top e_t + b_{\text{sal}}\right), \qquad
m^{\text{topic}}_{t-1} = \frac{N_{t-1}}{\max(D_{t-1}, 10^{-4})} \\
N_t &= N_{t-1} + \alpha_t e_t, \qquad D_t = D_{t-1} + \alpha_t
\end{aligned}
```

话题向量仅通过线性投影注入第 $`l \in \{3, 7, 11, 15\}`$ 层的 ALIF 驱动输入：$`e^{\text{topic}}_{t,l} = W^{\text{top}}_l m^{\text{topic}}_{t-1}`$。

### 3.2 深度可分离因果短卷积（`CausalShortConv1d`, $`k=4`$）
在每一层 ALIF 之前以及每个 MoM 记忆体的 $`(k, q, v)`$ 投影之后，均采用 4-tap 因果深度卷积 + SiLU（流式推理仅需保存最近 3 步环形缓存 $`[x_{t-3}, x_{t-2}, x_{t-1}]`$）：

```math
y_{t,c} = \mathrm{SiLU}\!\left(\sum_{j=0}^{3} w_{c,j}\, x_{t-3+j, c} + b_c\right), \qquad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}}
```

### 3.3 硬 `0/1` ALIF 脉冲皮层柱（每 token 双生物微步）
第 $`l`$ 层将 `d_model = 1280` 划分为 $`G = 40`$ 个皮层柱 × $`C = 32`$ 个独立神经元。先经短卷积得到 $`h^{\text{conv}}_t = \mathrm{ShortConv}_l(h_t)`$，再计算标准化突触输入：

```math
\begin{aligned}
\tilde{u}_t &= W_{\text{in}}\mathrm{LN}_{\text{in}}(h^{\text{conv}}_t) + b_{\text{in}} + \mathbf{1}_{l \in \{3,7,11,15\}}\, e^{\text{topic}}_{t,l} \\
u_t &= \mathrm{LN}_{\text{no-affine}}(\tilde{u}_t) \in \mathbb{R}^{40 \times 32}
\end{aligned}
```

神经元生物参数由可训练对数参数经有界/正定映射得到（且时间常数跨层 `L0 → L17` 单调递增）：

```math
\lambda_v = \sigma(d_v), \quad \kappa_v = \sqrt{1 - \lambda_v}, \quad \lambda_a = \sigma(d_a), \quad \beta_a = \mathrm{softplus}(b_a), \quad \theta_0 = \mathrm{softplus}(\tau_0)
```

在每个皮层柱 $`g \in \{0,\dots,39\}`$ 内部，携带局部 $`32\times 32`$ 侧向突触权重 $`W^{\text{loc}}_g \in \mathbb{R}^{32 \times 32}`$，每 token 推进**两个生物微步**（Microstep 0 注入外部驱动 $`u_t`$，Microstep 1 执行柱内侧向脉冲传播）：

```math
\begin{aligned}
&\textbf{微步 0：} & v_t^{(0)} &= \lambda_v v_{t-1} + \kappa_v u_t + s_{t-1} W^{\text{loc}}, & \theta_t^{(0)} &= \theta_0 + \beta_a a_{t-1} \\
& & s_t^{(0)} &= \mathbf{1}\!\left[v_t^{(0)} - \theta_t^{(0)} \ge 0\right] \in \{0, 1\}, & \tilde{v}_t^{(0)} &= v_t^{(0)} - \theta_t^{(0)} s_t^{(0)}, & a_t^{(0)} &= \lambda_a a_{t-1} + (1 - \lambda_a) s_t^{(0)} \\
&\textbf{微步 1：} & v_t^{(1)} &= \lambda_v \tilde{v}_t^{(0)} + s_t^{(0)} W^{\text{loc}}, & \theta_t^{(1)} &= \theta_0 + \beta_a a_t^{(0)} \\
& & s_t^{(1)} &= \mathbf{1}\!\left[v_t^{(1)} - \theta_t^{(1)} \ge 0\right] \in \{0, 1\}, & v_t &= v_t^{(1)} - \theta_t^{(1)} s_t^{(1)}, & a_t &= \lambda_a a_t^{(0)} + (1 - \lambda_a) s_t^{(1)}
\end{aligned}
```

两微步平均脉冲发放率与输出残差为：

```math
r^{\text{spike}}_t = \frac{1}{2}\!\left(s_t^{(0)} + s_t^{(1)}\right), \qquad o^{\text{alif}}_t = \tanh(v_t) + r^{\text{spike}}_t, \qquad h_t \leftarrow h_t + W_{\text{out}}\mathrm{LN}_{\text{out}}(o^{\text{alif}}_t)
```

- **反向替代梯度（Fast-Sigmoid Surrogate BPTT）**：前向严格使用硬 `0/1` 阶跃函数，反向在融合 Triton 扫描核内采用 $`\frac{\partial s}{\partial v} = \frac{1}{(1 + \gamma |v - \theta|)^2}`$（$`\gamma = 10`$）。
- **稳态发放率正则**：$`\mathcal{L}_{\text{hom}} = \frac{0.10}{L}\sum_{l=0}^{L-1} (\bar{r}^{\text{spike}}_l - r^{\ast})^2`$，使 18 层稳定在 `~10.9%–14%`（`~86%–89%` 严格为 `0`）。

---

### 3.4 键寻址稀疏冻结混合记忆 `MoM v2`（`pulser_v6_mom.py` / `pulser_v61_fast.py`）

挂于全部 9 个奇数层 $`l \in \{1, 3, 5, 7, 9, 11, 13, 15, 17\}`$，每 Bank 拥有 $`H = 20`$ 个头、键维 $`K = 128`$、值维 $`V = 64`$，以及 `1` 个常驻共享槽 $`M^{\text{sh}}_{b,h} \in \mathbb{R}^{128 \times 64}`$ + $`E = 31`$ 个路由情景槽 $`M^{\text{rt}}_{b,e,h} \in \mathbb{R}^{128 \times 64}`$。

#### 恒定 $`O(1)`$ 状态体积精确计算

```math
9\text{ Banks} \times (1 + 31)\text{ Slots} \times 20\text{ Heads} \times 128 \times 64 \times 4\text{ bytes (FP32)} = 188{,}743{,}680\text{ bytes} = \mathbf{188.74\text{ MB}}
```

#### 键值构造与收缩负特征值 Householder 门控
记 $`\bar{h}_t = \mathrm{LN}_h(h_t)`$，写键来自**上一步**归一化隐状态 $`\bar{h}_{t-1}`$（杜绝自抄袭捷径，强制联想绑定）：

```math
\begin{aligned}
k_t &= \mathrm{norm}\!\left(\mathrm{ShortConv}_k(W_k \bar{h}_{t-1})\right) \in \mathbb{R}^{20 \times 128}, \qquad
q_t = \mathrm{norm}\!\left(\mathrm{ShortConv}_q(W_q \bar{h}_t)\right) \in \mathbb{R}^{20 \times 128} \\
v_t &= \begin{cases}
\mathrm{ShortConv}_v(W_v \bar{h}_t), & b < 8 \text{（语义记忆体）} \\
\mathrm{norm}(e_t) + W_{v,\text{res}}\bar{h}_t, & b = 8 \text{（末层词表直拷记忆体）}
\end{cases}
\end{aligned}
```

分头动态衰减与写入率满足**严格收缩谱界** $`|\lambda| < 1`$（允许特征值落入 $`(-0.95 d_t, +d_t)`$，实现比普通正步长更强的 Householder 原地反相覆写与纠错）：

```math
\begin{aligned}
[g^{\text{dec}}_t,\, g^{\beta}_t] &= W_{\text{gates}}\bar{h}_t + b_{\text{gates}} \in \mathbb{R}^{40} \\
d_t &= 0.80 + 0.19995\,\sigma(g^{\text{dec}}_t) \in (0.80,\, 0.99995) \quad (\text{最长半衰期约 } 14{,}000\text{ tokens}) \\
\beta_t &= 1.95\,\sigma(g^{\beta}_t) \in (0,\, 1.95), \qquad \eta_t = d_t \beta_t
\end{aligned}
```

#### 1) 常驻共享工作槽（Slot 0）Delta-Rule 更新与读取

```math
\begin{aligned}
v^{\text{old}}_t &= (M^{\text{sh}}_{t-1})^\top k_t \\
M^{\text{sh}}_t &= d_t M^{\text{sh}}_{t-1} + \eta_t\, k_t (v_t - v^{\text{old}}_t)^\top = d_t M^{\text{sh}}_{t-1}\!\left(I - \beta_t k_t k_t^\top\right) + \eta_t k_t v_t^\top \\
r^{\text{sh}}_t &= (M^{\text{sh}}_t)^\top q_t
\end{aligned}
```

#### 2) 键寻址读写解耦 + 30 槽原地零衰减冻结（Slots 1..31）
通过无 softmax 竞争的 DeepSeek 式有界 Sigmoid 路由，**写入槽位由键上下文 $`\bar{h}_{t-1}`$ 决定，读取槽位由查询上下文 $`\bar{h}_t`$ 决定**：

```math
\begin{aligned}
s_w &= \arg\max_{e \in \{0,\dots,30\}} \sigma(W_{\text{rt}} \bar{h}_{t-1})_e, \qquad g_w = \max_e \sigma(W_{\text{rt}} \bar{h}_{t-1})_e \\
s_r &= \arg\max_{e \in \{0,\dots,30\}} \sigma(W_{\text{rt}} \bar{h}_t)_e, \qquad g_r = \max_e \sigma(W_{\text{rt}} \bar{h}_t)_e
\end{aligned}
```

**核心冻结方程**：

```math
M^{\text{rt}}_{t,e} = \begin{cases}
d_t M^{\text{rt}}_{t-1, s_w} + (\eta_t g_w)\, k_t\!\left(v_t - (M^{\text{rt}}_{t-1, s_w})^\top k_t\right)^\top, & e = s_w \\
M^{\text{rt}}_{t-1, e} \quad \textbf{（零计算、零衰减、原地永久冻结！）}, & e \ne s_w
\end{cases}
```

随后在写入后执行零衰减读取并融合回主干：

```math
r^{\text{rt}}_t = g_r \cdot (M^{\text{rt}}_{t, s_r})^\top q_t, \qquad r^{\text{total}}_t = r^{\text{sh}}_t + r^{\text{rt}}_t, \qquad h_t \leftarrow h_t + W_{\text{out,m}}\mathrm{LN}_{\text{out,m}}(r^{\text{total}}_t)
```

训练期加入 Switch 负载均衡辅损与轻量 z-loss（$`\mathcal{L}_{\text{lb}} = E \sum_e f_e P_e + 10^{-3}\mathbb{E}[\mathrm{logsumexp}(\ell)^2]`$），实测 31 个情景槽全部满活（`31.0/31`，熵比 `0.984`）。

#### 3) WY 分块并行 Tensor Core Delta-Rule（训练加速核心）
训练期按 `(batch, slot)` 经 GPU 基数排序将命中同一槽位的 token 压缩为变长流，每 $`C = 32`$ 步切块，利用严格下三角矩阵 $`L_{ij} = \mathbf{1}_{i > j}\, \beta_i e^{g_i - g_j} \langle k_i, k_j\rangle`$（其中 $`g_i = \sum_{u \le i}\ln d_u`$）与 Neumann 单位下三角逆 $`A = (I + L)^{-1}`$ 构建 WY 因子：

```math
W_{\text{blk}} = A\,(\beta \gamma \odot K_{\text{blk}}), \qquad U_{\text{blk}} = A\,(\eta \odot V_{\text{blk}})
```

块间递推 $`S_{c+1} = \gamma_{\text{end}} S_c + \tilde{K}_c^\top (U_c - W_c S_c)`$ 与解耦零拷贝只读查询完全在 Blackwell Tensor Core 上以矩阵乘运行，且与单步流式推理在 FP32 下保持 **`< 2 × 10⁻⁶` 逐位等价**！

---

### 3.5 SwiGLU 慢权重知识库、防幻影直拷门 `z_copy` 与单遍融合 LM-Head
每层末尾经全宽 SwiGLU：

```math
[a_t, b_t] = W_{12}\mathrm{LN}_{\text{ffn}}(h_t), \qquad h_t \leftarrow h_t + W_3\!\left(\mathrm{SiLU}(a_t) \odot b_t\right)
```

18 层结束后，取末层词表记忆体（Bank 8）读出 $`r^{\text{lex}}_t`$ 与终层隐状态 $`h^{\text{fin}}_t = \mathrm{LN}_{\text{final}}(h_t^{(18)})`$，由防幻影词级直拷门动态混合主语义 logits 与词表精准直拷 logits：

```math
\begin{aligned}
\rho_t &= \sqrt{\frac{1}{1280}\sum_{i=1}^{1280} (r^{\text{lex}}_{t,i})^2 + 10^{-6}}, \qquad
g^{\text{copy}}_t = \mathrm{softplus}(c_{\text{scale}})\,\sigma\!\left(\mathrm{MLP}_{\text{copy}}\!\left([h^{\text{fin}}_t;\,\rho_t]\right)\right) \\
z_t &= E\, h^{\text{fin}}_t + b_{\text{out}} + g^{\text{copy}}_t \cdot \widehat{E}\,\mathrm{norm}(r^{\text{lex}}_t) \in \mathbb{R}^{65536}
\end{aligned}
```

**WebGPU 单遍融合恒等式（节省 89 MB 显存与带宽！）**：令 $`\nu_i = (\|E_i\|_2^2 + 10^{-6})^{-1/2}`$（仅占 `256 KB` FP32），则：

```math
z_{t,i} = \langle E_i,\, h^{\text{fin}}_t \rangle + b_{\text{out},i} + \left(g^{\text{copy}}_t \nu_i\right) \langle E_i,\, \mathrm{norm}(r^{\text{lex}}_t)\rangle
```

在 WebGPU `lm_head_q8_fused` 着色器中只需扫描**一遍** `Q8_0` 共享词表权重即可同时算完主语义与词级直拷！

---

## 4. 优化器：Moonlight-RMS Muon + Fused AdamW
- 对全部 2D 隐藏层大矩阵（`min(m, n) >= 64`）采用 **5 步 Newton-Schulz 正交化 Muon**（$`\mathrm{NS}_5(G)`$，Moonlight RMS 缩放 $`0.2\sqrt{\max(m, n)}`$），仅需单一动量缓冲；
- 对 Embedding、ALIF 生物参数、ShortConv、LayerNorm、MoM 路由与直拷门采用 **Fused AdamW**。

---

## 5. 下一代预告：Pulser V7（`1.37B-A0.47B`）核心数学升级

正在 RTX PRO 5000 上全速长训的 **Pulser V7** 在完整继承 ALIF + `MoM v2` 的基础上，新增两大核心方程：

1. **脉冲驱动微柱稀疏 FFN（`40 × 384 top-6 + d_shared=1024`，1 对 1 耦合 ALIF 40 列脉冲密度 $`c_t \in [0,1]^{40}`$）**：

   ```math
   \begin{aligned}
   \ell^{\text{ffn}}_t &= W_{\text{rt,ffn}}\mathrm{LN}(h_t) + c_t \odot \mathrm{softplus}(g_{\text{spike}}), \qquad
   \mathcal{I}_t = \mathrm{TopK}_6\!\left(\sigma(\ell^{\text{ffn}}_t)\right) \\
   y_t &= \mathrm{SwiGLU}_{\text{sh}}(h_t) + \sum_{k \in \mathcal{I}_t} \sigma(\ell^{\text{ffn}}_{t,k})\,\mathrm{SwiGLU}_k(h_t)
   \end{aligned}
   ```

2. **自适应 `1..24` 轮皮层-海马循环思考核（`L6..L11` + 零初始化跳次嵌入 $`p_r = E_{\mathrm{loop}}[r]`$ + 收缩阻尼残差 + 只读多跳 MoM）**：

   ```math
   \begin{aligned}
   h^{(r)}_{\text{in}} &= (1 - \alpha) h^{(r-1)} + \alpha x_{\text{anchor}} + p_r, \qquad \alpha = \sigma(g_{\text{inj}}) \\
   h^{(r)} &= h^{(r-1)} + \gamma_{\text{step}} \odot \mathrm{LN}_{\text{loop}}\!\left(\mathcal{F}^{\text{readonly}}_{\text{core}}(h^{(r)}_{\text{in}},\, \mathcal{M}_0) - h^{(r)}_{\text{in}}\right)
   \end{aligned}
   ```

   其中 Pass 0 写一次 MoM 记忆 $`\mathcal{M}_0`$，所有思考跳次 $`r \ge 1`$ 严格执行零污染只读多跳查询（`decay=1.0, eta=0.0`），保障任意循环步数下 **FP32 训推逐位等价（`< 1.4 × 10⁻⁶`）**，并由收敛度自监督早停头 `halt_head` 实现推理期逐 token 动态深度！
