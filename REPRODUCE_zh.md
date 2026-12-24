# 无痛复现与运行指南 — Pulser 架构（`E2-MP Spiking v5`）

**[English](REPRODUCE.md) | [中文无痛复现指南](REPRODUCE_zh.md) | [中文主页](README_zh.md)**

本指南专为外部读者编写，目标只有一个：**clone 仓库后零摸索、无隐藏路径、直接复制粘贴即可完成自检、推理、Web 交互或从零复现训练**。

---

## 1. 什么是 **Pulser**？（对应 Transformer 的脉冲机制）

**Pulser** 是我们提出的一套对应 **Transformer** 的纯脉冲序列建模机制：

| 对比维度 | **Transformer** | **Pulser（`E2-MP Spiking v5`）** |
| :--- | :--- | :--- |
| **核心序列混合机制** | 稠密 $O(L^2)$ Self-Attention | **硬 `0/1` ALIF 脉冲皮层柱**（每层 `40 × 32` 神经元，融合 Triton 扫描核） |
| **工作记忆与上下文** | 随长度线性膨胀的 KV Cache（$O(L)$ 显存） | **4-Bank 多时间尺度 Delta-Rule 快权重 `M`**（恒定 **`1.31 MB`** $O(1)$ 状态） |
| **长期世界知识存储** | FFN / SwiGLU | **14 层全宽 SwiGLU（`1280 → 3584 → 1280`）** |
| **神经元激活稀疏度** | 稠密连续浮点数 | **严格二进制 `0/1` 脉冲**（平均发放率 `~14.5%`，每步 `~85.5%` 严格为 `0`） |
| **流式长对话开销** | 越聊越慢、显存越涨越大 | 第 1 轮与第 1,000 轮**同样恒定速度与 `1.31 MB` 内存** |
| **精确词级召回** | Attention 拷贝头 | **Bank 3 词表空间快权重 + 防幻影直拷门 `z_copy`** |

---

## 2. 两分钟配好环境

### 作者实测参考软硬件环境（基准复现配置）
本仓库全部曲线与评测数据均在以下单卡环境中真实跑出：
- **GPU**：`1× NVIDIA RTX PRO 5000 Blackwell`（`48 GB` GDDR7，限功耗 `260 W`，驱动 `580.196.11`）
- **CPU / 内存 / 系统**：`AMD Ryzen 9 7945HX（32 线程）` · `44 GiB RAM` · `Linux 6.14.0-29-generic`
- **软件栈**：`Python 3.12.3` · `PyTorch 2.11.0+cu130` · `CUDA 13.0` · `Triton 3.6.0` · `Transformers 5.27.1` · `NumPy 2.5.5` · `PyArrow 26.0.1`

### 最低硬件要求
- **纯 CPU 推理**：任意笔记本/服务器（内存 `>= 4 GB`）；
- **GPU 推理 / Web 界面**：任意 CUDA 显卡（显存 `>= 4 GB`，335M 实际仅占 `~1.7 GB` 显存）；
- **30 秒最小训练自检（`quick_demo_train.py`）**：任意 Linux / WSL2 CUDA 显卡（`>= 8 GB` 显存，支持 Triton）；
- **全量 335M 预训练 / SFT**：单卡 `>= 24 GB`（调小 `--bs`、增大 `--grad-accum` 数学等价；`48 GB` 可原生跑满 `BS=8, T=2048`）。

### 一键安装
```bash
git clone https://github.com/hyuangx/Pulser.git
cd Pulser

python3 -m venv .venv
source .venv/bin/activate

# Linux CUDA 环境安装 PyTorch + 依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```
*(若在 macOS 或无卡电脑只跑 CPU 推理，直接 `pip install torch -r requirements.txt` 即可。)*

---

## 3. 30 秒零下载一键自检（最推荐先跑！）

无需下载任何外部数据集，一条命令即可验证 Pulser 的 Triton 前/反向核、硬 `0/1` ALIF 皮层柱与 4-Bank Delta-Rule `M`，并现场证明**并行训练与 $O(1)$ 流式推理严格数值等价**，顺手微训 30 步并流式生成：

```bash
python3 quick_demo_train.py
```
正常输出将包含：
- `Train-vs-Stream max abs diff = ~1e-05 (PASS)`（严格数值等价）
- `ce` 损失平滑下降，同时脉冲发放率稳在 `~14.5%` 附近
- 自动保存测试权重并完成 $O(1)$ 流式续写验证！

*(如果显卡 `>= 24 GB`，可加 `--full` 直接验证完整的 `335.4M` 维度。)*

---

## 4. 加载预训练权重直接推理（无需自己训练！）

从 **[GitHub Releases `v0.5.0`](https://github.com/hyuangx/Pulser/releases/tag/v0.5.0)** 下载 Apache-2.0 无损混合精度权重（`642.2 MiB`，大矩阵 `fp16` + 脉冲阈值/门控精确 `fp32`）：

```bash
curl -L -o pulser_v5_335m_sft_v2_fp16.pt \
  https://github.com/hyuangx/Pulser/releases/download/v0.5.0/pulser_v5_335m_sft_v2_fp16.pt
```

> **词表零配置**：首次运行时 `train_e2mp_clean1m.py` 会自动拉取 Apache-2.0 的 `HuggingFaceTB/SmolLM2-360M` 分词器；若已下载到本地 `./tokenizer/` 目录（或设置 `export E2MP_TOKENIZER=/你的路径`），则纯离线秒加载。

### 方式一：启动极简 Web 界面（「思考原子」）
```bash
# GPU 运行（仅占 ~1.7 GB 显存）
python3 e2mp_v5_web_qa.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --host 0.0.0.0 --port 8486

# 纯 CPU 运行（普通笔记本/Mac 无需显卡也能直接聊！）
python3 e2mp_v5_web_qa.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --host 127.0.0.1 --port 8486 --cpu
```
浏览器打开 **`http://127.0.0.1:8486/`**（桌面与手机自动适配）：
- **`直答`（`direct`）**：查百科、日常英文对话、JSON/邮件格式化、写 Python 代码、多轮 `M` 记忆与改口覆写；
- **`思考`（`think`）**：多步数学题、逻辑应用题（输出精炼 `<think>...</think>` 思维链）；
- **`工具`（`tool`）**：自动调用 AST 安全计算器与隔离沙箱 `python_exec` 实跑并返回结果；
- **顶栏权重热切换**：将多个 `.pt` 放入 `./runs/` 对应路径后，可在顶栏 1.5 秒原地切换模型对比效果，零额外显存。

### 方式二：终端命令行流式对话（零前端）
```bash
# GPU 运行
python3 inference_cli.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --mode direct

# 纯 CPU 运行（无 GPU 也能直接聊）
python3 inference_cli.py --ckpt pulser_v5_335m_sft_v2_fp16.pt --mode direct --cpu
```

---

## 5. 完整从零训练复现流程（选读）

全部脚本统一读取 `export E2MP_ROOT=/你的工作目录`（默认就是当前仓库根目录）。

### 步骤 1：预训练底座（`14.55B` tokens，Stage 1 + Option C 退火）
1. 从 Hugging Face 下载对应开源语料（`FineWeb-Edu` / `Wikipedia 20231101.en` / `Cosmopedia-v2` / `FineMath-4plus` / `the-stack-smol-xl` Python）至 `$E2MP_ROOT/data/`；
2. 依次运行主预训练与深度退火：
   ```bash
   python3 e2mp_v5_train.py
   python3 e2mp_v5_train_optC.py
   ```
   *零损失随时暂停*：在运行目录下新建空文件 `STOP_AND_SAVE`（或发 `SIGTERM`），程序会自动原子保存 `CHECKPOINT_latest.pt` 后优雅退出。

### 步骤 2：零串味单样本 SFT（`SFT v2`，Apache-2.0 合规）
**Pulser 架构避坑铁律**：由于慢衰减快权重 `M` 半衰期长达 `~3,500` tokens，**绝不能把多条无关对话硬拼进同一窗口训练**，否则必然跨样本串味！请直接用我们已写好的单样本建库与训练脚本（每条独立从 `M_0 = 0` 启动，pad + `-100` mask）：
```bash
# 1. 构建单条独立对话 SFT v2 缓存（纯 CPU，约 3-5 分钟）
python3 e2mp_v5_build_sft_v2_corpus.py

# 2. 启动 SFT v2（5,000 步，48 GB 单卡约 2 小时；24 GB 显存改 --bs 4 --grad-accum 8）
python3 e2mp_v5_train_sft_v2.py --steps 5000 --bs 8 --grad-accum 4
```

### 步骤 3：可验证强化学习 RLVR（`Dr. GRPO`，默认严格 Apache-2.0 合规）
```bash
# 5 大可验证域：沙箱 Python 单测 / <think> 数学 / 真工具执行 / 基础事实 / 多轮 M 覆写与拒答
# 注：非商用数据集（allenai/sciq）已默认关闭，确保 Apache-2.0 合规。
python3 e2mp_v5_train_rlvr.py --steps 240 --group-size 8 --beta-kl 0.04
```

### 步骤 4：9 维综合验收 & 6 轴解剖诊断
```bash
# 9 维综合验收（含隔离沙箱真跑 Python 单测 pass@1）
python3 eval_v5_9dim.py --ckpt /path/to/MODEL_v5_sft_v2_best.pt --out eval_9dim.json --skip-blind

# 6 轴高压解剖复测
python3 eval_v5_forensic.py
```

---

## 6. 常见问题速查（Troubleshooting）

| 现象 | 解决办法 |
| :--- | :--- |
| macOS / Windows 提示装不上 `triton` | Triton 训练核仅需在 **Linux + CUDA**（或 Windows WSL2）跑；**推理（`--cpu`）完全不依赖 Triton**，任意电脑可直接跑！ |
| 24 GB 显存跑 SFT 报 OOM | 把 `--bs` 减半、`--grad-accum` 翻倍，数学上 100% 等价。 |
| 国内访问 Hugging Face 慢 | 先执行 `export HTTP_PROXY=... HTTPS_PROXY=...`，或手动下载 `HuggingFaceTB/SmolLM2-360M` 词表文件放到 `./tokenizer/`。 |
| 问简单百科在 `思考` 模式答偏了 | 百科、日常对话、写代码请用 **`直答`** 模式；多步数学与应用题再切 **`思考`** 模式。 |
