# Pulser 架构设计与数学原理详解

**[English](ARCHITECTURE.md) | [中文架构与原理详解](ARCHITECTURE_zh.md) | [中文主页](README_zh.md)**

本文详细拆解 **Pulser** 机制在 **E2-MP Spiking v5**（`335,446,819` 参数）中的完整架构设计、数学公式、Triton 融合核实现与关键训练规律。

---

## 1. 设计哲学：`P`（慢权重皮层）+ `M`（快权重赫布突触）双系统

传统 **Transformer** 依靠把历史每个 token 的 Key/Value 全量存进显存（**KV Cache**，$O(L)$ 显存膨胀），并在每一步对全序列做稠密点积（预填充 $O(L^2)$ 计算，生成阶段每步 $O(L)$ 访存）。

**Pulser** 完全移除 Self-Attention，采用类脑的**快慢双记忆分工**：
1. **慢权重皮层 `P`（`272.5M` 骨干 + `62.9M` 共享词表）**：
   - **硬 `0/1` ALIF 脉冲皮层柱**：承担时间动态积分、柱内局部循环微电路与高度稀疏的二进制信号路由；
   - **14 层全宽 SwiGLU（`1280 → 3584 → 1280`，约 `193M` 参数）**：承载长期压缩的世界知识、语法与代码规律。
2. **快权重突触 `M`（`327,680` 条动态突触 = 恒定 `1.31 MB` $O(1)$ 状态）**：
   - **4-Bank 多时间尺度 Delta-Rule 快权重记忆**：在推理过程中逐 token 实时在线更新突触矩阵，承担工作记忆、多跳实体绑定与**原地事实覆写**，状态体积永不随对话长度增长。

---

## 2. 参数账本（总计 `335,446,819`）

| 模块 | 规格配置 | 参数量 | 占比 |
| :--- | :--- | :---: | :---: |
| 共享 Embedding / LM-Head | `49,152 × 1,280` + `out_bias` | `62.96M` | `18.8%` |
| 14 层硬 `0/1` ALIF 脉冲皮层柱 | `40 柱 × 32 神经元`，柱内 `W_loc[40, 32, 32]` | `~47.0M` | `14.0%` |
| 14 层 SwiGLU 慢权重知识库（`P`） | `1280 → 3584 → 1280`（`w12`, `w3`, `LN`） | `~192.8M` | `57.5%` |
| 4-Bank Delta-Rule 快权重投影 | `L3, L6, L9, L12`，`H=20, K=64, V=64` | `~26.2M` | `7.8%` |
| 全局话题锚点 `M_topic` + `z_copy` 门 | `L4, L7, L10, L13` + 直拷 MLP | `~6.5M` | `1.9%` |
| **合计** | **14 层，零 Self-Attention** | **`335,446,819`** | **`100%`** |

---

## 3. 硬 `0/1` ALIF 脉冲皮层柱（`e2mp_v4_model.py`, `e2mp_v4_kernels.py`）

每层将 `d_model = 1,280` 划分为 **`G = 40` 个皮层柱 × `C = 32` 个脉冲神经元**（14 层共 `17,920` 个神经元）。每个 token 在柱内推进 **2 个生物微步**（$m \in \{1, 2\}$），柱内 `32×32` 局部循环突触权重 $W_{\text{loc}}[g] \in \mathbb{R}^{32 \times 32}$ 常驻 GPU 寄存器/SRAM：

$$
\begin{aligned}
u_t &= W_{\text{in}}\,\text{LN}(h_t) + e^{\text{topic}}_t \\
v_{t}^{(m)} &= \lambda_v v_{t}^{(m-1)} + (1 - \lambda_v)\left(u_t + s_{t}^{(m-1)} W_{\text{loc}}\right) \\
\theta_{t}^{(m)} &= \theta_0 + \beta_a\, a_{t}^{(m-1)} \\
s_{t}^{(m)} &= \mathbf{1}\!\left[v_{t}^{(m)} \ge \theta_{t}^{(m)}\right] \in \{0, 1\} \quad \text{（严格离散硬脉冲）} \\
v_{t}^{(m)} &\leftarrow v_{t}^{(m)} - s_{t}^{(m)} \theta_{t}^{(m)} \quad \text{（膜电位软复位）} \\
a_{t}^{(m)} &= \lambda_a a_{t}^{(m-1)} + s_{t}^{(m)} \quad \text{（自适应阈值疲劳累积）}
\end{aligned}
$$

- **跨层多时间尺度分层**：膜电位衰减从浅层 `L0` 到深层 `L13` 单调递增（`decay_lo: -0.8 → 3.6`，`decay_hi: 1.2 → 5.8`），浅层响应局部词法与标点，深层积分篇章语义；
- **快速 Sigmoid 替代梯度 BPTT**：前向严格输出离散 `0/1` 脉冲，反向在融合 Triton 核内用平滑替代导数 $\frac{\partial s}{\partial v} = \frac{1}{(1 + \gamma |v - \theta|)^2}$ 精确回传梯度；
- **稳态发放率正则**：训练损失加入 $0.10 \sum_{l=0}^{13} (\bar{s}_l - 0.145)^2$，实测 14 层发放率稳定落在 **`13.8%–16.8%`**（无死层、无过曝层，任意时刻约 **`85.5%` 神经元严格输出 `0`**，为未来稀疏 C++/CUDA 端侧推理预留天然加速空间）。

---

## 4. 4-Bank 多时间尺度 Delta-Rule 快权重记忆 `M`（`e2mp_v5_model.py`）

挂接于 **`L3 / L6 / L9 / L12`**，每个 Bank 维护 `H = 20` 个独立联想记忆矩阵 $M_{b,h} \in \mathbb{R}^{64 \times 64}$：

- **严格 $O(1)$ 恒定显存账本**：
  $$4\text{ Banks} \times 20\text{ 头} \times 64 \times 64 \times 4\text{ 字节 (FP32)} = 1,310,720\text{ 字节} = \mathbf{1.31\text{ MB}}$$
  无论对话进行到第 50 个 token 还是第 50,000 个 token，流式记忆体积恒为 `1.31 MB`。

- **误差校正型 Delta-Rule 在线更新**：
  键向量 $k_t = \widehat{W_k h^{\text{norm}}_{t-1}}$ 取自前一步归一化隐状态（防自激），查询 $q_t = \widehat{W_q h^{\text{norm}}_t}$ 取自当前隐状态，每头衰减 $d_t \in (0.82, 0.9998)$ 与写入率 $\eta_t \in (0, 0.95)$ 由输入动态门控：
  $$
  \begin{aligned}
  v^{\text{old}}_t &= M_{t-1}\, k_t \\
  M_t &= d_t\, M_{t-1} + \eta_t\, (v_t - v^{\text{old}}_t)\, k_t^\top \\
  r_t &= M_t\, q_t
  \end{aligned}
  $$
  **为什么用 Delta-Rule 而不是简单累加线性注意力？**  
  普通累加式线性注意力（$M_t = d_t M_{t-1} + v_t k_t^\top$）在用户中途改口（如项目代号 `DELTA-9 → OMEGA-4`）时会把新旧值叠加混在一起；而 Delta-Rule 先读出并减去旧绑定 $v^{\text{old}}_t = M_{t-1} k_t$ 再写入新值，从而天然支持**原地精准覆写**（9 维评测 Dim 5 覆写 `2/2` 满分，5 轮高压干扰实测精准改口）。

- **4 个 Bank 的时间尺度分工**：
  - **Bank 0（`L3`）**：`decay_lo=1.0, decay_hi=3.5` — 短程句法与短语绑定；
  - **Bank 1（`L6`）**：`decay_lo=1.8, decay_hi=4.5` — 段落级实体-属性绑定；
  - **Bank 2（`L9`）**：`decay_lo=2.4, decay_hi=5.2` — 跨轮次关系与多跳推理；
  - **Bank 3（`L12`，`lexical_mode=True`）**：`decay_lo=2.8, decay_hi=5.6`（最慢头 `d = 0.9998`，半衰期约 `3,500` tokens）— 直接在**归一化词表嵌入空间**存储值向量（`norm(emb_t) + W_v_res h_t`），专攻罕见专有名词的精确直拷。

---

## 5. 全局显著性话题场 `M_topic` 与防幻影词级直拷门 `z_copy`

1. **全局话题锚点 `M_topic`**：
   通过因果显著性门 $\alpha_t = \sigma(w_{\text{sal}}^\top e_t)$ 在 $O(1)$ 状态里维护历史词向量的加权均值：
   $$\text{topic}_{t-1} = \frac{\sum_{j < t} \alpha_j e_j}{\sum_{j < t} \alpha_j + \epsilon}$$
   投影注入 `L4 / L7 / L10 / L13` 的脉冲皮层柱，防止长文本生成发生话题漂移。
2. **防幻影直接词表拷贝门 `z_copy`**：
   Bank 3 读出的词表空间向量 $r_{\text{lex}}$ 直接与归一化词表矩阵做余弦匹配，并经动态门控叠加到主输出头 logits 上：
   $$z_{\text{copy}} = \text{softplus}(\gamma_{\text{copy}}) \cdot \sigma\!\left(\text{MLP}([h_{\text{fin}}, \|r_{\text{lex}}\|_{\text{rms}}])\right) \cdot \left(\hat{E}\,\hat{r}_{\text{lex}}\right)$$
   $$\text{logits}_t = z_{\text{main}, t} + z_{\text{copy}, t}$$
   当问题需要一字不差召回上下文中的生僻人名、代号（`OMEGA-4`、`Dr. Sato`、`Tromso`）时，该门自动打开，是 Pulser 盲测多跳记忆（`mhCE = 0.75, EM = 47.0%`）大幅领先同尺寸 Transformer 的核心功臣之一。

---

## 6. 全序列融合 Triton 核与严格等价保证

若用普通 Python `for t in range(2048)` 串行循环，训练吞吐会跌到 `< 500 tok/s`。我们在 `e2mp_v4_kernels.py` 与 `e2mp_v5_kernels.py` 中实现了**零 Python 时间循环的全序列融合 Triton 前/反向核**：
- 每个线程块将整个 `32×32` 柱内权重 `W_loc` 或 `64×64` 快权重头 `M_h` 驻留在 SRAM/寄存器中一口气扫完整个序列；
- 反向 BPTT 每隔 `chk = 8` 步存一次轻量化状态检查点（`m_chk`），在单张 RTX PRO 5000 Blackwell 上实现 **`~26,200 tok/s`** 持续吞吐；
- **训练 ≡ 流式严格数值等价**：FP32 下并行 `forward_seq(x)` 与逐 token 流式 `step_infer(state, x_t)` 最大绝对误差 `< 1e-5`（运行 `python3 quick_demo_train.py` 可 5 秒现场验证）。

---

## 7. 面向快权重架构的关键后训练规律：零串味单样本 SFT

Transformer 做 SFT 时习惯把 5–8 条无关对话拼成一条 `2048` 序列再配块对角注意力掩码；但对 **Pulser**（以及任何带慢衰减状态的递归/快权重模型），**跨对话硬拼接却不重置 `M` 会把前一条对话的记忆串味到下一条**，导致长训崩溃与答非所问。

在 `e2mp_v5_build_sft_v2_corpus.py` 与 `e2mp_v5_train_sft_v2.py` 中，我们改为**每条样本严格只装 1 组完整独立对话（`<= 1024` tok，每条从 `M_0 = 0` 启动，prompt 与 padding 掩码为 `0`）**，实测彻底根治跨对话串味：`eduCE` 稳在 `2.5436 (48.8%)`，域外工具泛化从 `0/5` 跃升至 `5/5`，高难 Python 从 `0/6` 跃升至 `3/6`。
