# Pulser — 零注意力的脉冲神经网络架构（Transformer 替代路线）

**[English](README.md) | [中文](README_zh.md) | [架构与原理详解](ARCHITECTURE_zh.md) | [无痛复现与运行指南](REPRODUCE_zh.md) | [数据与协议合规核查报告](DATA_AND_LICENSE_AUDIT.md)**

> **3.35 亿参数硬 `0/1` ALIF 脉冲皮层柱 + 恒定 `1.31 MB` $O(1)$ Delta-Rule 快权重记忆 `M` — 零 Self-Attention，零 KV Cache。**  
> *参考实现：`E2-MP Spiking v5`（交互演示：**思考原子 / Thinking Atom**）*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Mechanism](https://img.shields.io/badge/核心架构-Pulser_(零注意力)-purple.svg)]()
[![Params](https://img.shields.io/badge/参数量-335.4M-informational.svg)]()
[![State](https://img.shields.io/badge/流式状态-1.31_MB_O(1)-brightgreen.svg)]()
[![Interactive Explainer](https://img.shields.io/badge/下一代_V6mom-交互式原理演示-10b981.svg)](https://hyuangx.github.io/Pulser/explainer/)

---

## 下一代架构预告：Pulser V6mom *（正在训练中）*

> [!NOTE]
> **版本差异说明（`V6mom` vs `v5`）**：下方交互式演示展示的是下一代架构 **Pulser V6mom**，与本仓库当前开源的 `Pulser v5` 有显著架构升级。相比 `v5` 的单池稠密快权重记忆（`1.31 MB`、纯英文），`V6mom` 升级为 **32 槽键寻址稀疏混合记忆（Key-Addressed Sparse `MoM v2`，恒定 `188.74 MB`——容量为 `v5` 的 `240×`，每 token 仅计算 2 个槽位、其余 30 个槽位原地零衰减冻结）**，并扩展至 18 层更稀疏的硬 `0/1` ALIF 脉冲皮层（`~10.9%` 发放率）与中英双语/医学/代码联合预训练。
>
> **训练进展**：`Pulser V6mom` **目前正在持续预训练中**，但早期 checkpoint 已在**数据效率**、**超长上下文抗干扰召回（恒定 $O(1)$ 显存下实现 >15× 抗干扰延伸）**及**双语泛化能力**上展现出相比 `v5` 的明显优势。

[![Pulser V6mom 交互式原理演示 — 点击体验](docs/explainer/preview.png)](https://hyuangx.github.io/Pulser/explainer/)

<p align="center">
  <a href="https://hyuangx.github.io/Pulser/explainer/"><b>🚀 打开 Pulser V6mom 交互式原理页面（GitHub Pages）</b></a>
</p>

---

## 1. 什么是 Pulser？（Pulser 对比 Transformer）

如果说 **Transformer** 是以稠密 $O(L^2)$ Self-Attention 与线性膨胀的 KV Cache 为核心的架构，那么 **Pulser**（`E2-MP Spiking v5` / **思考原子**）就是一套完全抛弃 Self-Attention、以**离散硬 `0/1` ALIF 脉冲皮层柱 + 多时间尺度 Delta-Rule 赫布快权重 `M`** 为核心的类脑架构：

| 对比维度 | **Transformer** | **Pulser（`E2-MP Spiking v5`）** |
| :--- | :--- | :--- |
| **序列交互机制** | 稠密 $O(L^2)$ Self-Attention | **硬 `0/1` ALIF 脉冲皮层柱**（`40 × 32` 神经元/层，融合 Triton 扫描核） |
| **工作记忆与上下文** | 随长度膨胀的 KV Cache（$O(L)$） | **4-Bank Delta-Rule 快权重 `M`**（恒定 **`1.31 MB`** $O(1)$ 状态） |
| **激活稀疏度** | 稠密连续浮点 | **严格二进制 `0/1` 脉冲**（平均 `~14.5%` 发放，每步 `~85.5%` 严格为 `0`） |
| **长期世界知识** | FFN / SwiGLU | **14 层全宽 SwiGLU（`1280 → 3584 → 1280`）** |
| **流式长对话开销** | 越聊越慢、显存线性增长 | 第 1 轮与第 1,000 轮**同样恒定速度与 `1.31 MB` 内存** |

> **原创性说明**：据作者所知，本项目是 **Pulser** 机制的**首个公开且完整跑通端到端训练与推理的实现**——将多层硬 `0/1` ALIF 脉冲皮层柱（自研全序列融合 Triton 扫描核）与多 Bank、多时间尺度 Delta-Rule 快权重记忆 `M` 及词级直拷门 `z_copy` 耦合，在单张工作站 GPU 上零 Self-Attention 完成从零预训练（`14.55B` tokens）、零串味单样本 SFT 与可验证强化学习全闭环。本实现吸收了前人在脉冲神经网络（ALIF / 替代梯度）与线性快权重记忆（Delta Rule）领域的理论基础，提供了这一具体耦合架构的首个开源工程基线与完整实测数据。

### 架构总览图与原理解析

![Pulser 架构图](assets/pulser_architecture.svg)

*完整的数学推导（硬 `0/1` ALIF 双微步动力学、替代梯度 BPTT、Delta-Rule 原地覆写机理、`M_topic`、`z_copy`、全序列融合 Triton 扫描核、零串味单样本 SFT 原理）请查阅 **[架构与原理详解（ARCHITECTURE_zh.md）](ARCHITECTURE_zh.md)**。*

### 核心架构特征
- **总参数量 `335,446,819`（`335.4M`）**：`62.9M` 共享词表 Embedding（`SmolLM2` 49,152 英文 BPE，Apache-2.0）+ `272.5M` 纯脉冲骨干。
- **14 层 × `d_model = 1280` 硬 `0/1` ALIF 皮层柱**：每层 `40` 个皮层柱 × `32` 个神经元（共 `17,920` 个脉冲神经元），每 token `2` 个生物微步，全序列融合 Triton 前/反向扫描核（`e2mp_v4_kernels.py` / `e2mp_v5_kernels.py`）；稳态正则锚定在 **`~14.5%–15.6%` 发放率**（每步约 `85%` 神经元严格输出 `0`）。
- **14 层全宽 SwiGLU（`1280 → 3584 → 1280`）**：承担长期世界知识慢权重存储（`P`）。
- **4-Bank 多时间尺度 Delta-Rule 快权重记忆 `M`**（挂于 `L3 / L6 / L9 / L12`）：
  - 每 Bank `H = 20` 头 × `K = 64` × `V = 64`（共 `327,680` 条动态突触）；
  - 分头衰减初始化横跨 `[0.82, 0.9998]`（最长半衰期约 `3,500` tokens）；
  - **严格 $O(1)$ 恒定流式显存状态：仅 `1.31 MB`**，聊多长都不膨胀；
  - Bank 3（`L12`）工作在词表语义空间，配合防幻影直拷门 `z_copy`；
  - 全局显著性话题场 `M_topic` 因果注入 `L4 / L7 / L10 / L13`。

```text
Token IDs (49,152 BPE, Apache-2.0 SmolLM2 词表)
   │
   ▼
共享 Embedding (49,152 × 1280) ──► Bank 3 词表空间与 z_copy 锚定
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 14 层纯脉冲皮层骨干 (L0 .. L13, d_model = 1280, 零 Self-Attention)       │
│  ├─ 硬 0/1 ALIF 皮层柱 (40 柱 × 32 神经元 / 层)                          │
│  │    · 全序列融合 Triton 扫描核 + 快速 Sigmoid 替代梯度 BPTT            │
│  │    · 稳态正则目标发放率 14.5%（~85.5% 严格为 0）                      │
│  ├─ 慢权重世界知识库 P：SwiGLU(1280 → 3584 → 1280)                       │
│  ├─ 4-Bank Delta-Rule 快权重记忆 M（L3 / L6 / L9 / L12）                 │
│  │    · M ← decay · M + eta · (v - M k) k^T   [恒定 1.31 MB O(1)]       │
│  └─ 全局话题锚点 M_topic（L4 / L7 / L10 / L13）+ 直拷门 z_copy           │
└─────────────────────────────────────────────────────────────────────────┘
   │
   ▼
共享 LM-Head (tied) + z_copy ──► Next-Token Logits (49,152)
```

---

## 2. 真实无滤镜评测成绩

### 2.1 预训练缩放规律与同词表 1:1 盲测（`SmolLM2 49,152`, `seg = 384`）
单张 48 GB GPU 从零预训练 `14.55B` 英文 + Python 语料（Stage 1 + Option C 扩训 + Phase 2 深度退火）。实测严格服从 Chinchilla/Hoffmann 幂律缩放（`FineWeb-Edu` 拟合 $\beta = 0.265, \text{RMSE} = 0.00544$）。

| 模型 | 架构 | 预训练语料量 | 盲测 `eduCE` ↓ (Top-1 ↑) | 盲测 `eduRep` ↓ | 盲测多跳 `mhCE` ↓ (EM ↑) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SmolLM2-360M` Base *(参考标尺)* | Transformer (Attention) | `4,000B` | `1.9960 (55.1%)` | `1.144` | `1.22 (25.8%)` |
| `SmolLM2-360M-Instruct` *(参考标尺)* | Transformer (Attention) | `4,000B + 后训练` | `2.2162 (51.6%)` | — | — |
| **E2-MP Spiking v5** (Stage 1, `200k`) | **硬 0/1 ALIF + 4-Bank `M`** | `6.55B` | `2.5578 (47.7%)` | `1.590` | `0.80 (44.4%)` |
| **E2-MP Spiking v5** (Option C + 退火, `244k`) | **硬 0/1 ALIF + 4-Bank `M`** | **`14.55B`**（仅 0.36%） | **`2.4443 (49.8%)`** | **`1.485`** | **`0.75 (47.0%)`** |

*仅使用 `SmolLM2-360M` `0.36%` 的数据量且零 Self-Attention，E2-MP Spiking v5 在盲测多跳记忆检索上大幅领先（`mhCE 0.75 / EM 47.0%` vs `1.22 / 25.8%`）。*

### 2.1.1 真实训练与 Loss 曲线（67 个盲测实录节点，单位：nats）

![Pulser 训练与盲测曲线](assets/pulser_training_curves.svg)

**预训练与深度退火完整轨迹（`3.77B → 14.55B` tokens，持续吞吐 `~26,200 tok/s`）**

| 阶段 | 步数 | 累计 Token | 盲测 `eduCE` ↓ | `eduTop1` ↑ | 盲测 `eduRep` ↓ | 盲测 `mhCE` ↓ (`EM` ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 | `115k` | `3.77B` | `2.6974` | `45.6%` | — | `0.99 (33%)` |
| Stage 1 | `150k` | `4.92B` | `2.6248` | `46.7%` | — | `0.91 (39%)` |
| Stage 1 | `175k` | `5.73B` | `2.5732` | `47.3%` | — | `0.80 (44%)` |
| Stage 1（最优） | `195k` | `6.39B` | `2.5578` | `47.5%` | `1.590` | `0.85 (39%)` |
| Option C P1.5 | `60k` | `8.52B` | `2.5651` | `47.4%` | `1.569` | `0.84 (37%)` |
| Option C P1.5 | `150k` | `11.47B` | `2.5460` | `47.7%` | `1.569` | `0.86 (42%)` |
| Option C P1.5 | `210k` | `13.44B` | `2.5139` | `48.1%` | `1.525` | `0.82 (43%)` |
| Option C 退火 P2 | `225k` | `13.93B` | `2.5134` | `48.5%` | `1.503` | `0.77 (47%)` |
| Option C 退火 P2 | `230k` | `14.09B` | `2.4890` | `48.8%` | `1.501` | `0.75 (44%)` |
| Option C 退火 P2 | `235k` | `14.25B` | `2.4650` | `49.3%` | `1.484` | `0.76 (45%)` |
| Option C 退火 P2 | `240k` | `14.42B` | `2.4502` | `49.7%` | **`1.481`** | `0.75 (44%)` |
| **Option C 封板终盘** | **`244k`** | **`14.55B`** | **`2.4443`** | **`49.8%`** | `1.485` | **`0.75 (47%)`** |

**零串味单样本 `SFT v2` 训练曲线（`BS=8, T=1024, GA=4`，总耗时 `127.4 min`）**

| 步数 | 耗时 | 训练 `ce` | 盲测 `eduCE` (`Top1`) | `swM` | 盲测 `mhCE` (`EM`) | 6 项硬探针 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1,000` | `25.1m` | `~2.18` | `2.4968 (49.1%)` | `1.97` | `0.75 (45%)` | `3/6` |
| `2,000` | `50.7m` | `~2.14` | `2.5255 (48.9%)` | `2.05` | `0.74 (45%)` | `4/6` |
| `3,000` | `76.3m` | `~2.13` | `2.5388 (48.6%)` | `2.07` | `0.76 (47%)` | `4/6` |
| `4,000` | `101.9m` | `~1.97` | `2.5408 (48.8%)` | `2.09` | `0.76 (46%)` | `4/6` |
| **`5,000`（最优）** | **`127.4m`** | **`~2.01`** | **`2.5436 (48.8%)`** | **`2.06`** | **`0.75 (47%)`** | **`5/6`** |

### 2.1.2 实验硬件与软件条件（真实记录）

| 类别 | 实测配置详情 |
| :--- | :--- |
| **GPU** | **`1× NVIDIA RTX PRO 5000 Blackwell`**（`48,935 MiB` / `48 GB` GDDR7，长期稳态限功耗 **`260 W`**，驱动 `580.196.11`） |
| **CPU 与内存** | `AMD Ryzen 9 7945HX`（`32` 线程） · `44 GiB` 系统内存 |
| **操作系统与内核** | `Linux 6.14.0-29-generic`（Ubuntu） |
| **Python / PyTorch / CUDA** | `Python 3.12.3` · `PyTorch 2.11.0+cu130` · `CUDA 13.0` |
| **核心计算与数据依赖** | `Triton 3.6.0` · `Transformers 5.27.1` · `NumPy 2.5.5` · `PyArrow 26.0.1` |
| **实测吞吐与墙钟耗时** | 预训练持续吞吐 **`~26,200 tok/s`**（`BS=8, T=2048, GA=2`，`bf16`+TF32）；Option C 扩训+退火（`8.0B` tok）：**`85.7 小时`**；`SFT v2`（`5,000` 步）：**`2.1 小时`**；`RLVR`（`240` 步 / `9,600` 轨迹）：**`1.1 小时`** |

### 2.2 关键架构发现：快权重 `M` 的零串味单样本 SFT（`SFT v2`）
常规把多条无关对话拼入同一 `2048` 窗口的 SFT 打包方式，会导致慢衰减快权重 `M`（半衰期 ~3,500 tok）跨对话串味。改为**单条独立对话样本（每条从 `M_0 = 0` 初始化，pad + `-100` mask）**后（`e2mp_v5_train_sft_v2.py`），跨样本串味被彻底根治：

| 评测维度 | SFT v1 (`1.5k`, 拼接) | **SFT v2 (`5k`, 零串味)** *(Apache-2.0 合规)* | SOUP a35 (`0.65 SFT v2 + 0.35 RLVR`) *(研究版)* |
| :--- | :---: | :---: | :---: |
| 锁定盲测 `eduCE` (Top-1) | `2.5517 (48.3%)` | **`2.5436 (48.8%)`** | **`2.5438 (48.8%)`** |
| 多跳盲测 `mhCE` (EM) | `0.76 (48.0%)` | `0.75 (47.0%)` | **`0.75 (48.0%)`** |
| 虚构多跳 `M`（Dim 4） | `2/3` | **`3/3 (100%)`** | **`3/3 (100%)`** |
| 多轮改口覆写 `M`（Dim 5） | `1/2` | **`2/2 (100%)`** | **`2/2 (100%)`** |
| 域外工具泛化（6 轴测试） | `0/5` | **`5/5 (100%)`** | **`5/5 (100%)`** |
| 沙箱实跑 Python `pass@1`（Dim 7 / 高难 6 轴） | `3/6` / `0/6` | **`3/6` / `3/6`** | `3/6` / `2/6` |
| 世界知识（Dim 2） | `8/10` | `6/10` | **`7/10`** |
| `<think>` 算术（Dim 3） | `4/5` | `3/5` | **`4/5`** |
| 诚实拒答防幻觉（Dim 8） | `2/2` | `1/2` | **`2/2 (100%)`** |
| 干净 EOS 停机率（Dim 9） | `90.6%` | `87.5%` | **`100.0% (32/32)`** |

### 2.3 真实输出范例（来自 Apache-2.0 合规版 `SFT v2` 实测原样日志）

以下均为 `335M` 零注意力 **Pulser**（`MODEL_v5_sft_v2_best.pt`，贪心解码 `T = 0.0`）的**真实未修饰输出**：

#### 1. 世界知识直答（`direct` 模式）
> **User:** `Who is Bill Gates?`  
> **Pulser:** Bill Gates is an American business magnate, investor, and philanthropist. He is the founder and chairman of Microsoft, which is one of the largest and most successful companies in the world.

> **User:** `Explain briefly why the sky appears blue.`  
> **Pulser:** The sky appears blue because of the scattering of light by molecules in the atmosphere. Blue light is scattered more than other colors because it travels in shorter, smaller waves.

#### 2. 结构化指令遵循与逻辑陷阱识破（`direct` 模式）
> **User:** `Return a JSON object with keys 'city' and 'country' for Tokyo.`  
> **Pulser:**
> ```json
> {"city": "Tokyo", "country": "Japan"}
> ```

> **User:** `If all roses are flowers and some flowers fade quickly, does it follow that all roses fade quickly?`  
> **Pulser:** No, it does not follow that all roses fade quickly because all roses are flowers. *（准确识破三段论逻辑谬误）*

#### 3. 多步 `<think>` 数学推理（`think` 模式）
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

#### 4. 真工具调用与隔离沙箱闭环执行（`tool` 模式）
> **User:** `Use Python to sort the list [9, 3, 7, 1, 5] in ascending order and print the result.`  
> **Pulser 发出工具调用：**
> ```xml
> <tool_call>
> {"name": "python_exec", "arguments": {"code": "print(sorted([9, 3, 7, 1, 5]))"}}
> </tool_call>
> ```
> **沙箱实跑回传 → 最终回答：** `The sorted list is [1, 3, 5, 7, 9].`

> **User:** `Calculate (125 + 375) * 14.`  
> **Pulser 发出工具调用：**
> ```xml
> <tool_call>
> {"name": "calculator", "arguments": {"expression": "(125 + 375) * 14"}}
> </tool_call>
> ```

#### 5. 招牌能力：5 轮带干扰 $O(1)$ `1.31 MB` 快权重 `M` 记忆与原地改口覆写（`direct` 模式）
> **Turn 1（存入双事实）：** `Please remember two facts: my project code is DELTA-9 and my mentor is Dr. Sato.`  
> **Pulser：** `Got it—I'll remember that your project code is DELTA-9 and your mentor is Dr. Sato.`  
> **Turn 2（插入无关干扰题）：** `By the way, what is the boiling point of water in Celsius?`  
> **Turn 3（中途改口覆写）：** `Update: my project code has changed from DELTA-9 to OMEGA-4.`  
> **Pulser：** `Updated! Your project code has changed from DELTA-9 to OMEGA-4.`  
> **Turn 4（校验新值）：** `What is my current project code?`  
> **Pulser：** **`Your current project code is OMEGA-4.`** *（Delta-Rule 精准原地覆写，零串味）*  
> **Turn 5（校验未改旧值）：** `And who is my mentor?`  
> **Pulser：** **`Your mentor is Dr. Sato...`** *（恒定 1.31 MB 快权重完好保留早期事实）*

#### 6. 沙箱单测实过 Python 编程（`direct` 模式）
> **User:** `Write a Python function factorial(n) that returns n!.`  
> **Pulser:**
> ```python
> def factorial(n):
>     if n == 0:
>         return 1
>     else:
>         return n * factorial(n-1)
> ```

### 2.4 诚实边界说明
- **当前 v5 仅支持英文**：底层采用 `SmolLM2 49,152` 纯英文词表（仅含约 80 个汉字 token），暂不支持中文对话。
- **335M 容量与模式边界**：百科问答、日常对话与写代码请使用 **`直答 (direct)`** 模式；多步数学与应用题再切 **`思考 (think)`** 模式（在思考模式下问简单百科会因独白过长导致“过度思考幻觉”）。
- **推理速度**：当前为稠密 PyTorch 参考实现，尚未编写利用 `~85%` 二进制零稀疏的专属 C++/CUDA 稀疏推理核。

---

## 3. 快速开始（免训练，直接开箱推理！）

### 方式一：下载 Apache-2.0 预训练权重直接聊天 / 跑代码（最推荐，无 GPU 也能纯 CPU 跑！）

从 **[GitHub Releases `v0.5.0`](https://github.com/hyuangx/Pulser/releases/tag/v0.5.0)** 直接下载混合精度无损权重（大矩阵 `fp16` + 脉冲阈值/门控/归一化精确 `fp32`，仅 **`642 MiB`**，实测与 `1.3 GB` `fp32` 权重逐字 100% 一致）：

```bash
pip install -r requirements.txt

# 1. 下载 Apache-2.0 SFT v2 对话助手权重（642 MiB）
curl -L -o pulser_v5_335m_sft_v2_fp16.pt \
  https://github.com/hyuangx/Pulser/releases/download/v0.5.0/pulser_v5_335m_sft_v2_fp16.pt

# 2. 启动极简 Web 界面（默认 GPU；普通电脑无显卡末尾加 --cpu 即可！）
python3 e2mp_v5_web_qa.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --host 0.0.0.0 --port 8486
# 浏览器打开 http://127.0.0.1:8486/

# 或直接终端命令行流式对话（支持 GPU 或 --cpu）
python3 inference_cli.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --mode direct
```

| Release 权重文件（`v0.5.0`，Apache-2.0） | 大小 | 用途 | SHA256 前缀 |
| :--- | :---: | :--- | :---: |
| [`pulser_v5_335m_sft_v2_fp16.pt`](https://github.com/hyuangx/Pulser/releases/download/v0.5.0/pulser_v5_335m_sft_v2_fp16.pt) | `642.2 MiB` | 开箱对话助手（`直答 / 思考 / 工具` + Python + 多轮 `M` 覆写） | `da32f5584a1aa023` |
| [`pulser_v5_335m_base_14p5b_fp16.pt`](https://github.com/hyuangx/Pulser/releases/download/v0.5.0/pulser_v5_335m_base_14p5b_fp16.pt) | `642.2 MiB` | `14.55B` 封板预训练底座（`eduCE 2.4443`，供科研复现与微调） | `b2f06ef98e90cb23` |

### 方式二：30 秒零下载一键架构自检（CUDA GPU）
```bash
python3 quick_demo_train.py
```
无需下载任何外部数据，30 秒内完成 Pulser Triton 核编译、并行训练与 $O(1)$ 流式推理严格数值等价校验、30 步微训与流式生成！完整步骤请看 **[无痛复现与运行指南（REPRODUCE_zh.md）](REPRODUCE_zh.md)**。

---

## 4. 作者、开源协议与合规说明

- **作者**：黄亮（Huang Liang） · 邮箱：`15201920@qq.com`
- **本仓库全部原创代码**采用 **[Apache License 2.0](LICENSE)** 开源。
- 本仓库**不重新分发**任何第三方原始数据集或第三方模型权重。
- 如需公开分发训练产出的 `.pt` 模型权重，请务必先阅读 **[DATA_AND_LICENSE_AUDIT.md](DATA_AND_LICENSE_AUDIT.md)** 与 **[NOTICE](NOTICE)**：**`Base 14.55B`** 与 **`SFT v2`** 所用上游资源均具备宽松开源/署名协议（Apache-2.0 / MIT / ODC-By / CC-BY-4.0 / CC-BY-SA），而含非商用协议（`CC-BY-NC-3.0`）的 `allenai/sciq` 在本仓库的 `e2mp_v5_train_rlvr.py` 中已**默认禁用**。

### 引用格式
```bibtex
@misc{huang2026pulser,
  title  = {Pulser: A Zero-Attention Spiking Alternative to the Transformer (E2-MP Spiking v5)},
  author = {Huang, Liang},
  year   = {2026},
  note   = {Contact: 15201920@qq.com}
}
```
