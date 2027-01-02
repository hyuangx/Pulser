# Pulser V6.1mom — 零注意力双语脉冲大模型与 WebGPU 浏览器原生引擎

**[English](README.md) | [中文](README_zh.md) | [架构与完整数学推导](ARCHITECTURE_zh.md) | [无痛复现指南](REPRODUCE_zh.md) | [🚀 WebGPU 在线体验](https://hyuangx.github.io/Pulser/webgpu/) | [🧠 交互式原理解析](https://hyuangx.github.io/Pulser/explainer/) | [数据与协议合规核查](DATA_AND_LICENSE_AUDIT.md)**

<p align="center">
  <img src="assets/pulser_banner.jpg" alt="Pulser — 类脑稀疏脉冲皮层柱、冻结海马情景记忆与递归思绪涟漪" width="700" />
</p>

> **5.235 亿参数硬 `0/1` ALIF 脉冲皮层柱 + 恒定 `188.74 MB` $O(1)$ 键寻址稀疏冻结混合记忆 `MoM v2` — 零 Self-Attention，零 KV Cache，纯浏览器 WebGPU 实测 `126 tok/s`。**  
> *历史参考版本：`Pulser v5 (335M 纯英)` 完整代码与文档仍保留于本仓库（`v0.5.0` Tag）。*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Release-v0.6.1_(Pulser_V6.1mom)-0f766e.svg)]()
[![Params](https://img.shields.io/badge/参数量-523.5M_(双语+代码+医学)-informational.svg)]()
[![State](https://img.shields.io/badge/流式状态-188.74_MB_恒定_O(1)-brightgreen.svg)]()
[![Live Portal](https://img.shields.io/badge/🌐_在线体验与原理门户-hyuangx.github.io/Pulser-0f766e.svg)](https://hyuangx.github.io/Pulser/)
[![WebGPU Demo](https://img.shields.io/badge/WebGPU_在线推理-实测_126_tok/s-f59e0b.svg)](https://hyuangx.github.io/Pulser/webgpu/)
[![V7 Preview](https://img.shields.io/badge/下一代_Pulser_V7-1.4B--A0.5B_训练中-7c3aed.svg)](#6-下一代架构预告pulser-v7137b-a047b)

<div align="center">

### 🌐 在线交互门户：[**https://hyuangx.github.io/Pulser/**](https://hyuangx.github.io/Pulser/)

| [**🚀 WebGPU 浏览器零后端推理（实测 126 tok/s）**](https://hyuangx.github.io/Pulser/webgpu/) | [**🧠 交互式架构原理解析**](https://hyuangx.github.io/Pulser/explainer/) | [**⚡ 下一代 Pulser V7 预告（1.37B-A0.47B 训练中）**](#6-下一代架构预告pulser-v7137b-a047b) |
| :---: | :---: | :---: |

</div>

> [!IMPORTANT]
> **⚡ 下一代架构预告 · Pulser V7（`V7-1.4B-A0.5B`）正在全速训练中！**  
> 在完整继承零注意力硬 `0/1` ALIF 与 `188.74 MB` 冻结 `MoM v2` 的基础上，**Pulser V7** 引入 **40×384 脉冲驱动微柱稀疏 FFN（`1.37B` 总参 / `0.47B` 单轮激活，`4.0×` 知识容量）** + **自适应 `1..24` 轮皮层-海马循环思考核（`loop_emb[r]` + 严格只读多跳 MoM）** + **85% 高密严肃语料优先策略**。早期盲测已展现出 **`~1.4×–1.5×` 样本效率优势**，并在 `4,500 / 5,000 / 6,000` 步连续跑出**严格单调多微步增益 `R4 < R2 < R1`**（详看 [第 6 节](#6-下一代架构预告pulser-v7137b-a047b)）。

---

## 1. 核心架构：什么是 Pulser V6.1mom？

**Pulser V6.1mom** 是一套从零设计、完全抛弃 Transformer Self-Attention 与 KV Cache 的双语类脑脉冲大模型（`523,496,683` 参数，65,536 中英代码双语 BPE 词表，Apache-2.0 协议）：

| 维度 | 常规 Transformer | Pulser v5 (`v0.5.0`, 335M) | **Pulser V6.1mom (`v0.6.1`, 523.5M)** |
| :--- | :--- | :--- | :--- |
| **序列交互机制** | 稠密 $O(L^2)$ Self-Attention | 14 层硬 `0/1` ALIF 皮层柱 | **18 层 Causal ShortConv + 硬 `0/1` ALIF 皮层柱**（`40×32=1,280` 脉冲神经元/层，发放率 `~11%`，`~89%` 严格为 `0`） |
| **上下文记忆机制** | 随长度线性膨胀的 KV Cache ($O(L)$) | 4-Bank 稠密快权重 (`1.31 MB`) | **9-Bank × 32-Slot 键寻址冻结 `MoM v2`**（恒定 **`188.74 MB` $O(1)$**，容量为 v5 的 `240×`） |
| **抗干扰遗忘机制** | 依赖全量 KV 注意力 | 单矩阵持续衰减 | **每 token 仅读写 2 个槽（1 共享 + 1 路由 Top-1），其余 30 个槽原地零衰减冻结（`decay=1.0`）** |
| **快权重训练核** | FlashAttention | 串行/浅层扫描 | **WY 分块零拷贝 Tensor Core Delta-Rule**（支持负特征值 Householder 覆写，2K–16K 平坦吞吐） |
| **长期知识库 (`P`)** | SwiGLU | 14L × 3584 (`193M`) | **18L × 4096 全宽 SwiGLU（`283M`）+ `M_topic` 全局话题锚点 + `z_copy` 防幻影词级直拷门** |
| **语言与词表** | 多语言 | 纯英文 `49,152` | **中英双语 + Python + 医学 `65,536`（`uint16` 对齐）** |
| **浏览器端运行** | 长对话 KV 显存膨胀 | 仅 Python/PyTorch | **纯前端零依赖 WebGPU WGSL（~329 MiB 权重 + 188.74 MB 恒定状态，Apple Silicon 实测 `126 tok/s`）** |

```text
Token IDs (65,536 双语/代码 BPE, uint16 对齐)
   │
   ▼
共享 Embedding (65,536 × 1280) ──► 全局话题锚点 M_topic & Bank 8 词表空间直拷锚定
   │
   ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ 18 层零注意力脉冲皮层骨干 (L0 .. L17, d_model = 1280)                           │
│  ├─ Causal ShortConv1d (k=4) + 硬 0/1 ALIF 皮层柱 (40 柱 × 32 神经元 / 层)     │
│  │    · 每 token 2 生物微步，全序列融合 Triton 扫描核 + 替代梯度 BPTT            │
│  │    · ~89% 神经元严格输出 0，仅 ~11% 脉冲激活                                 │
│  ├─ 9-Bank 键寻址稀疏冻结 MoM v2（挂于 L1, L3, L5, L7, L9, L11, L13, L15, L17）│
│  │    · 1 常驻共享工作槽 + 31 路由情景槽（Top-1 读写解耦，30 槽零衰减冻结！）     │
│  │    · 负特征值收缩 Delta-Rule：M ← d·M + η·k(v - M^T k)^T [恒定 188.74 MB]   │
│  └─ 慢权重世界知识库 P：18 层 SwiGLU (1280 → 4096 → 1280)                       │
└───────────────────────────────────────────────────────────────────────────────┘
   │
   ▼
共享 LM-Head + 防幻影词级直拷门 z_copy ──► Next-Token Logits (65,536)
```

### 核心数学表示速览（完整逐算子推导见 [ARCHITECTURE_zh.md](ARCHITECTURE_zh.md)）

**1. 硬 `0/1` ALIF 双生物微步皮层柱**（`40 柱 × 32 神经元`，侧向突触 $`W^{\text{loc}}_g \in \mathbb{R}^{32\times 32}`$）：

```math
\begin{aligned}
v_t^{(0)} &= \lambda_v v_{t-1} + \sqrt{1-\lambda_v}\,u_t + s_{t-1} W^{\text{loc}}, \qquad
s_t^{(m)} = \mathbf{1}\!\left[v_t^{(m)} \ge \theta_0 + \beta_a a_t^{(m-1)}\right] \in \{0, 1\} \\
o^{\text{alif}}_t &= \tanh(v_t) + \tfrac{1}{2}\!\left(s_t^{(0)} + s_t^{(1)}\right)
\end{aligned}
```

**2. 键寻址解耦冻结混合快权重 `MoM v2`**（9 Banks × 32 槽 = 恒定 `188.74 MB`，写键来自 $`\bar{h}_{t-1}`$、查询来自 $`\bar{h}_t`$，特征值收缩至 $`(-0.95 d_t, +d_t)`$）：

```math
\begin{aligned}
M^{\text{rt}}_{t,e} &= \begin{cases}
d_t M^{\text{rt}}_{t-1, s_w} + (\eta_t g_w)\, k_t\!\left(v_t - (M^{\text{rt}}_{t-1, s_w})^\top k_t\right)^\top, & e = s_w \\
M^{\text{rt}}_{t-1, e} \;\;(\textbf{其余 30 槽零衰减冻结}), & e \ne s_w
\end{cases} \\
r_t &= (M^{\text{sh}}_t)^\top q_t + g_r (M^{\text{rt}}_{t, s_r})^\top q_t
\end{aligned}
```

**3. 防幻影词级直拷与 WebGPU 单遍融合 LM-Head**（$`\nu_i = (\|E_i\|_2^2 + 10^{-6})^{-1/2}`$）：

```math
z_{t,i} = \langle E_i,\, h^{\text{fin}}_t \rangle + b_{\text{out},i} + \left(g^{\text{copy}}_t \nu_i\right)\langle E_i,\, \mathrm{norm}(r^{\text{lex}}_t)\rangle
```

---

## 2. WebGPU 浏览器原生推理（零后端 · 纯本地显卡）

我们为 Pulser V6.1mom 编写了**零第三方依赖、纯 Core WebGPU 1.0 WGSL** 的原生流式推理引擎（[docs/webgpu/](docs/webgpu/)），无需 `shader-f16` 扩展、无需服务器后端、无需安装任何 Python 环境：

- **🌐 在线入口（GitHub Pages）**：[https://hyuangx.github.io/Pulser/webgpu/](https://hyuangx.github.io/Pulser/webgpu/)（支持远程 Hugging Face CORS 权重拉取 + 浏览器 `Cache API` 自动持久化，也支持「选择本地文件夹」100% 离线加载）
- **📦 极轻混合量化格式（Hybrid Q4_0 / Q8_0 / FP32）**：
  - 112 个骨干大矩阵：`Q4_0`（block=32, f16 scale）；
  - 65,536 双语共享 Embedding / LM-Head：**`Q8_0`**（单遍融合计算 `z_main + g_copy * z_copy`，免存第二份 `emb_norm` 省下 89 MB 显存与带宽！）；
  - 324 个敏感张量（全部 ALIF 生物参数、`w_loc`、LayerNorm、ShortConv、MoM 路由与门控）：**精确 `FP32`**；
  - **总权重体积仅 `329.3 MiB`（7 个 ~50 MiB 分片）**，加上 `188.74 MB` 恒定 `MoM v2` 状态，**浏览器总显存占用 `< 600 MB`（无论聊 1 轮还是 100 轮）**。
- **🔬 实机数值对齐与速度验收（Apple Silicon Metal-3，Chrome WebGPU）**：
  - **量化保真度（Python CPU 对照）**：FP32 vs Hybrid Q4_0/Q8_0 Logit 余弦相似度 = **`0.998936`**，Top-1/2/3 与 FP32 **完全一致**；
  - **分词器对齐（Node.js 对照 Rust `tokenizers`）**：`tokenizer_bpe.js` 逐 Token ID **100% 精确一致**；
  - **WebGPU WGSL vs PyTorch 逐位核验**：13/13 个着色器 0 校验错误，Top-1 **100% 命中**，Top-10 Logit 最大绝对误差仅 **`6.8 × 10⁻⁴`**；
  - **实测推理速度**：Cache 命中装入显存 **`202 ms`**，16-token 预填充 **`100 ms`**，自回归流式解码 **`126.1 tok/s`**！
- **🧠 内置实时脑科学遥测面板**：聊天时右侧实时渲染 **18 层硬 `0/1` ALIF 脉冲发放率柱状图** 与 **9-Bank × 32-Slot 冻结 MoM 槽位读写热图**，并内置一键「数值自检」按钮。

---

## 3. 详尽无滤镜训练全过程实录

与常见只报最终数字不同，下面完整公开 **Pulser V6.1mom** 在单张工作站 GPU（`1× NVIDIA RTX PRO 5000 Blackwell 48 GB`，长期稳态限功 **`250 W`**，`PyTorch 2.11+cu130`）上走过的**全部四个阶段、真实踩过的坑以及破局关键**：

![Pulser V6.1mom 完整 9.75B 训练曲线与 V7 预告对比](assets/pulser_v61_training_curves.svg)

### 阶段 0：零污染双语词表与 100% 合规语料池构建
- **自研 65,536 双语 BPE 词表**：基于中英百科/教育/Python 代码从零训练 `tokenizer_65k`（`uint16` 完美对齐，原生预留 `<|im_start|>`、`<|im_end|>`、`<think>`、`<tool_call>` 等 16 个特殊 token）。
- **严格开源协议审查（0% GPL / 0% 门控盗爬）**：构建总计 `~35.2B` 清洗语料池，全部来自 **Apache-2.0 / MIT / BSD / CC-BY-SA / ODC-By**（明确剔除了门控 `BAAI/IndustryCorpus2`、GPL-3.0 `BelleGroup` 与协议不透明数据集，详见 [DATA_AND_LICENSE_AUDIT.md](DATA_AND_LICENSE_AUDIT.md)）。

### 阶段 1–2：WSD 恒定高学习率主平台（`0 → 8.113B` tok，`123,787` 步，~`148 小时`）
- **优化器与加速演进**：
  - 起步期（`V6mom`）采用 AdamW，随后在线无缝升级为 **`V6.1mom` 零拷贝解耦 MoM 核 + 融合分块 LM-Head（省 14 GB 显存）+ Moonlight-Muon + Fused AdamW**，稳态吞吐提升至 **`~15,600 tok/s`（`~1.35B tok/天`）**，`BS=8 × T=2048 × GA=4 = 65,536 tok/步`，平台峰值 `LR = 5e-4`。
- **真实遇到的瓶颈与根因诊断**：
  - 到 `6.5B–8.11B`（`100k–123k` 步）时，锁定双语盲测 `BI` 从 `3.105` 仅缓降到 **`3.0744`**，`Py` 停滞在 **`1.7277`**，出现明显平台期。
  - **深度复盘定位两大原因**：① 主平台沿用了 `47.5%` 偏高占比的网页语料（`zh_fineweb_hq 25.5% + zh_fineweb_v2 5.5% + en_fineweb_edu 16.5%`），大量低密度网页噪声在高学习率下持续冲刷 `523.5M` 稠密 SwiGLU 的双语参数预算；② WSD 平台处于恒定高 `LR = 5e-4`，尚未进入余弦退火收敛期。

### 阶段 3：Plan-B 高质量黄金退火破局（`8.113B → 9.751B` tok，`25,000` 步，`~29 小时`）
我们永久备份了退火前高学习率主干断点，随后对语料配比实施**外科手术式换血**：
- **网页语料从 `47.5%` 暴砍至 `7.0%`（`zh_fineweb_v2 = 0%`）**；
- 引入新切制的 **`4.91B` Apache-2.0 中文高密 STEM/编程/数学/AI/科技教育语料**（`BAAI/IndustryCorpus` 非门控子集）+ 英文教科书 `Cosmopedia` + 数学推理 `FineMath` + AST 校验 Python + `271M` 双语高质量 QA；
- 配合 `LR 5e-4 → 1.5e-5` 余弦退火（`25,000` 步 = `1.64B` 高纯度 token），**所有盲测指标全线断崖式突破**：

| 里程碑节点 | 累计 Token | 双语均值 `BI` ↓ | 中文维基 `ZHw` ↓ (`Top1`) | 中文教育 `ZHe` ↓ | 英文教育 `ENe` ↓ (`Top1`) | 英文维基 `ENw` ↓ | Python `Py` ↓ (`BPB`) | 512 干扰召回 `DistRep` ↓ (`Top1` ↑) | MoM 路由 (`ent`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 主干起步 `@1k` | `0.07B` | `5.2058` | `5.6502` | `6.4415` | `4.5599` | `4.1718` | `3.6274` | `3.9372 (38.1%)` | `31/31 (0.964)` |
| 主干 `@5k` | `0.33B` | `3.7946` | `4.1991` | `4.4473` | `3.3526` | `3.1794` | `2.3736` | `1.6066 (69.6%)` | `31/31 (0.976)` |
| 主干 `@20k` | `1.31B` | `3.3641` | `3.7483` | `3.8963` | `2.9653` | `2.8467` | `1.9776` | `0.7273 (86.7%)` | `31/31 (0.986)` |
| 主干 `@60k` | `3.93B` | `3.1642` | `3.5376` | `3.6720` | `2.7705` | `2.6767` | `1.7963` | `0.5364 (91.0%)` | `31/31 (0.983)` |
| 主干收官 `@123k` | `8.06B` | `3.0799` | `3.4251` | `3.5873` | `2.6802` | `2.6269` | `1.7277` | `0.4785 (91.7%)` | `31/31 (0.978)` |
| Plan-B 退火 `@10k` | `8.77B` | `3.0861` | `3.3625 (39.6%)` | `3.7701` | `2.6029 (46.1%)` | `2.6088` | `1.5798` | `0.4106 (93.3%)` | `31/31 (0.976)` |
| Plan-B 退火 `@15k` | `9.10B` | `2.9989*` | `3.2642 (40.8%)` | `3.6704` | `2.5189 (47.3%)` | `2.5421` | `1.5158` | `0.3639 (94.7%)` | `31/31 (0.982)` |
| Plan-B 退火 `@20k` | `9.42B` | `2.9170*` | `3.1782 (42.1%)` | `3.5662` | `2.4454 (48.5%)` | `2.4782` | `1.4493` | `0.3727 (94.6%)` | `31/31 (0.983)` |
| **Plan-B 封板 `@25k`** | **`9.751B`** | **`2.8816*`** | **`3.1452 (42.3%)`** | **`3.5213`** | **`2.4114 (49.3%)`** | **`2.4485`** | **`1.4176 (0.506)`** | **`0.3722 (94.63%)`** | **`31/31 (0.984)`** |

**跨词表公平 BPB（Bits-Per-Byte）标尺对比**：
- **Python 代码（锁定盲测）**：Pulser V6.1mom（`9.75B` 双语，零注意力）= **`0.5057 BPB`**，大幅反超 `4,000B` 训练的 Transformer 标杆 `SmolLM2-360M`（`0.5848 BPB`）整整 **`-0.079 BPB`**！
- **英文教育（`BLIND_EDU60`）**：Pulser V6.1mom（`9.75B` 双语）= **`2.4114`（`0.7109 BPB`）**，以双语身份反超纯英文训练 `14.55B` 的上一代封版 `Pulser v5`（`2.4443` / `0.7102 BPB`）。

### 阶段 4：精炼混合版双语 SFT（`3,000` 步，`196M` tok，`~4.0 小时`）
- **数据构造（`203,621` 条，100% Apache-2.0 / MIT）**：
  - 清洗并**主动剥离** `Chinese-DeepSeek-R1-Distill` 中动辄上千字的冗长 `<think>` 独白（保留 84,933 条精炼直答，避免 523M 模型陷入过度思考幻觉）；
  - 保留 **43,562 条（`21.4%`）清晰步进数学推导**（`GSM8K` + 精炼中文数学）与 **93,857 条干净双语问答/代码/医疗对话**（`SmolTalk` Apache-2.0 子集 + `Huatuo26M-Lite`）。
- **Assistant-Only Loss Masking**：仅对助手回复与 `<|im_end|>` 计算交叉熵，`BS=2 × T=2048 × GA=16`，`LR 3e-5` 余弦衰减，`sft_ce` 平稳收敛至 **`1.45–1.59`**。

---

## 4. 优势与坦诚缺点（不吹不黑）

### ✅ 核心优势
1. **真正的零注意力 & 恒定 $O(1)$ 状态**：无 Attention 矩阵、无 KV Cache，无论对话多长，工作记忆永远锁死在 **`188.74 MB`**，速度与显存不衰减。
2. **键寻址冻结 `MoM v2` 抗干扰记忆**：31 个情景槽满活均匀分布（`ent = 0.984`，零路由坍塌），每步冻结 30 个无关槽实现零衰减保护，512-token 跨干扰精准召回率高达 **`94.63%`**。
3. **单卡高数据效率**：仅 `9.75B` 干净双语数据 + 单张 250W 消费/工作站级显卡，Python BPB 即显著领先 4T 参数同级 Transformer。
4. **原生极速 WebGPU 端侧生态**：`329 MiB` Hybrid Q4/Q8 在普通 Mac/PC 浏览器零后端跑出 **`126 tok/s`**，且与 PyTorch 数值对齐到 `6.8e-4`。
5. **100% 干净可商用协议**：全链路原创代码 + 清洗数据严格排除 GPL 与非商用语料。

### ⚠️ 诚实缺点与当前边界
1. **严重缺算力、远未充分训练（架构潜力尚未发挥）**：本模型完全由个人使用 **单张 250W 工作站 GPU** 从零训练，总计仅喂了 **`9.75B` token**——仅为主流同级小模型（如 `SmolLM2-360M` `4,000B` 的 **`0.24%`**、`Qwen2.5-0.5B` `18,000B` 的 **`0.05%`**），连工业界标准充分训练量（`100B–1T+`）的零头都远未达到。退火终盘时 Loss 曲线仍在持续下行，当前放出的权重仅是**严重算力受限下的早期验证产物**，零注意力脉冲 + `MoM v2` 架构的真实上限远未被充分释放（也非常欢迎有算力条件的社区或机构基于本开源代码继续扩展训练！）。
2. **523M 稠密参数容量天花板**：中英双语、医学常识与 Python 共同挤在 `283M` 稠密 SwiGLU 中，面对冷门百科事实、长链逻辑推理或复杂工程代码时，能力仍明显弱于 3B–7B 大模型，容易产生小模型常见的事实性幻觉。
3. **前期主干 47.5% 网页语料的弯路**：前 `8.11B` 语料网页占比过高导致中段学习效率放缓；尽管 Plan-B 退火大幅逆转，但若从第 0 步起即坚持高密严肃语料，底座上限本可更高（这一教训已直接固化为 V7 铁律）。
4. **单轮固定深度与 `2K` 预训练窗口**：V6.1 每个 token 固定执行 1 遍前向（无法对难题动态多算几步），且预训练未拉长至 8K–16K，超长文档跨段抽象推理能力有限。
5. **轻量化 SFT 边界**：本次 V6.1 仅完成了 3,000 步精炼 SFT（尚未做 RLVR 与工具调用微调），复杂指令遵循与边界防幻觉仍有明显提升空间。
6. **硬 `0/1` 稀疏算力红利待硬件/核级释放**：虽然 18 层 ALIF 实测 `~89%` 神经元严格输出 `0`，但目前 PyTorch 与 WebGPU 推理仍按稠密矩阵执行，尚未实现跳过零脉冲的事件驱动稀疏算子。

---

## 5. 快速开始（WebGPU / Python CLI）

### 方式一：浏览器零安装体验（推荐）
直接打开 **[Pulser V6.1mom WebGPU 页面](https://hyuangx.github.io/Pulser/webgpu/)**（Chrome 113+ / Edge 113+ / Safari 26+），点击「加载模型」或选择本地导出的 `webgpu_bundle` 文件夹即可开聊！

本地启动静态预览服务器（配合导出的 `webgpu_bundle`）：
```bash
# 1. 在 CPU 上把 .pt 权重导出为 329 MiB Hybrid Q4/Q8 WebGPU 分片（~4 秒完成）
python3 export_v61_webgpu.py \
  --sft-ckpt pulser_v61mom_523m_sft_fp16.pt \
  --out-dir ./release_v061

# 2. 软链到 docs/webgpu/weights 并启动本地静态服
cp tokenizer_65k/tokenizer.json ./release_v061/webgpu_bundle/
ln -sfn "$(pwd)/release_v061/webgpu_bundle" docs/webgpu/weights
python3 -m http.server 8490 --bind 127.0.0.1 --directory docs
# 打开 http://127.0.0.1:8490/webgpu/
```

### 方式二：Python 本地流式推理（支持 GPU 或纯 CPU）
从 **[GitHub Releases `v0.6.1`](https://github.com/hyuangx/Pulser/releases/tag/v0.6.1)** 下载混合精度无损权重（`1003.4 MiB`）：
```bash
pip install -r requirements.txt

# 交互式流式对话（GPU 自动启用，无显卡加 --cpu）
python3 pulser_v61_infer.py --ckpt pulser_v61mom_523m_sft_fp16.pt
```

| Release 权重文件（`v0.6.1`，Apache-2.0） | 大小 | 精度与用途 | SHA256 前缀 |
| :--- | :---: | :--- | :---: |
| `pulser_v61mom_523m_sft_fp16.pt` | `1003.4 MiB` | 双语连续多轮对话助手（Plan-B 退火 + 中文多轮与身份对齐 SFT） | `16c5fa6e7593ed36` |
| `pulser_v61mom_523m_base_9p75b_fp16.pt` | `1003.4 MiB` | `9.751B` 封板底座（`BI=2.8816`, `Py=1.4176`, `DistRep=94.63%`） | `99d81ea7ebcc170d` |
| `webgpu_bundle`（7 分片 + `manifest.json`） | `329.3 MiB` | WebGPU 浏览器原生推理（Hybrid Q4_0 + Q8_0 + FP32，cos=`0.9989`） | 见 `manifest.json` |

---

## 6. 下一代架构预告：Pulser V7（`1.37B-A0.47B`）

吸取 V6.1mom 的全部实战经验，**Pulser V7（`V7-1.4B-A0.5B`）现已正式在 RTX PRO 5000 Blackwell 上进入全速长训**，直击 V6.1 的两大核心瓶颈（容量天花板 + 固定单轮深度）：

1. **脉冲驱动微柱稀疏 FFN（`SpikingMicroColFFNV7`）**：
   - 将 40 个硬 `0/1` ALIF 皮层柱的真实脉冲发放密度 `col_act` **1 对 1 生物耦合**到 `40 × 384` SwiGLU 微柱专家（`top-6 + d_shared=1024`），由 Blackwell 原生 `torch._grouped_mm` 驱动；
   - **总知识容量暴涨至 `1.37B`（4.0× V6.1 知识库），单轮激活参数反降至 `0.47B`！**
2. **自适应 `1..24` 轮皮层-海马循环思考核（`L6..L11`）**：
   - 引入零初始化跳次嵌入 `loop_emb[r]`、收缩凸锚点残差精炼、内循环 ALIF 局部不应期微步，以及**严格只读多跳 MoM 检索**（Pass 0 写一次记忆，后续思考跳次 `decay=1.0, eta=0.0` 零污染多次查询，保证 **FP32 训推逐位等价 `< 1.4e-6`**！）；
   - 自监督收敛度早停头 `halt_head` 实现推理期简单 token 1 轮直出、难题最多自适应循环 24 轮，训练期坚持强循环配比 `E[R] = 2.25` 绝不妥协。
3. **85% 高质量严肃语料优先**：
   - 彻底吸取 V6.1 教训，主训语料直接采用 **85% 高密 STEM/数学/代码/教科书/百科/医学 + 仅 15% 高分 Web 保底（`zh_fineweb_v2 = 0%`）**。
4. **早期真实战报（截至 `0.36B` tok，稳态 `~7,700 tok/s`）**：
   - 相同 `0.328B` token 时，V7 盲测 **`BI = 3.6687*`** 相比 V6.1mom 同期（`3.7946`）直接领先 **`-0.126 nats`**，几乎追平 V6.1 跑 `0.459B` 的成绩，展现出 **`~1.4×–1.5×` 样本效率优势**；
   - 在 `4,500` 与 `5,000` 步已连续两轮跑出**严格单调多微步增益 `R4 < R2 < R1`**（随着 85% 严肃语料与 `loop_emb[r]` 持续发酵，预期多跳推理优势将进一步拉大）。

---

## 7. 历史版本（v5）与开源协议

- **Pulser v5（`335.4M` 纯英，`1.31 MB` $O(1)$ 快权重，`v0.5.0`）** 完整代码与复现指南保留于 [ARCHITECTURE_zh.md](ARCHITECTURE_zh.md) 与 [REPRODUCE_zh.md](REPRODUCE_zh.md)。
- **作者**：黄亮（Huang Liang） · 邮箱：`15201920@qq.com`
- **开源协议**：全部原创代码采用 **[Apache License 2.0](LICENSE)**；数据与第三方协议核查见 [DATA_AND_LICENSE_AUDIT.md](DATA_AND_LICENSE_AUDIT.md) 与 [NOTICE](NOTICE)。

### 引用格式（BibTeX / GitHub `CITATION.cff`）
如在科研或工程项目中参考或使用了 **Pulser**（`v5`、`V6.1mom` 或 `V7`），欢迎点击仓库右侧 **“Cite this repository”** 或使用下方 BibTeX 引用（详见 [CITATION.cff](CITATION.cff)）：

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
