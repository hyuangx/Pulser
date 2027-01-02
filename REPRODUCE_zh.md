# Pulser V6.1mom (`v0.6.1`) 无痛复现与运行指南

**[English](REPRODUCE.md) | [中文](REPRODUCE_zh.md) | [README](README_zh.md) | [架构与数学原理](ARCHITECTURE_zh.md)**

---

## 1. 环境准备

- **WebGPU 浏览器推理**：零安装！任意支持 WebGPU 的浏览器（Chrome 113+ / Edge 113+ / Safari 26+），无需 Python 或独立显卡驱动配置。
- **Python 本地推理与训练**：Python `3.10–3.12`、`PyTorch >= 2.6`（训练推荐 `2.11+cu130` 与 `Triton >= 3.2`；纯 CPU 推理无需 CUDA）。

```bash
pip install -r requirements.txt
```

---

## 2. 路径 A：开箱流式聊天（GPU 或纯 CPU）

从 **[GitHub Releases `v0.6.1`](https://github.com/hyuangx/Pulser/releases/tag/v0.6.1)** 下载混合精度无损对话权重（`1003.4 MiB`，Apache-2.0）：

```bash
curl -L -o pulser_v61mom_523m_sft_fp16.pt \
  https://github.com/hyuangx/Pulser/releases/download/v0.6.1/pulser_v61mom_523m_sft_fp16.pt

# 交互式流式聊天（有 GPU 自动上卡，无显卡加 --cpu）
python3 pulser_v61_infer.py --ckpt pulser_v61mom_523m_sft_fp16.pt

# 单次提问测试
python3 pulser_v61_infer.py --ckpt pulser_v61mom_523m_sft_fp16.pt \
  --prompt "Write a Python function binary_search(arr, target) that returns the index or -1."
```

---

## 3. 路径 B：一键导出 WebGPU 权重并在本地浏览器实测

```bash
# 1. 纯 CPU 导出 Hybrid Q4_0 + Q8_0 + FP32 分片（总计 329.3 MiB，约 4 秒）
#    追加 --verify-cpu 可同时输出 FP32 vs Q4/Q8 余弦对照与 golden_ref.json
python3 export_v61_webgpu.py \
  --sft-ckpt pulser_v61mom_523m_sft_fp16.pt \
  --out-dir ./release_v061 \
  --verify-cpu \
  --tokenizer tokenizer_65k/tokenizer.json

# 2. 复制词表并挂载到 docs/webgpu/weights（已被 .gitignore 忽略）
cp tokenizer_65k/tokenizer.json ./release_v061/webgpu_bundle/
ln -sfn "$(pwd)/release_v061/webgpu_bundle" docs/webgpu/weights

# 3. 启动本地静态服务并在浏览器打开
python3 -m http.server 8490 --bind 127.0.0.1 --directory docs
# 访问 http://127.0.0.1:8490/webgpu/ ，点击「加载模型」→「数值自检」即可现场核验！
```

---

## 4. 路径 C：单卡复现架构自检与全阶段训练（CUDA GPU）

### 4.1 30 秒验证并行分块训练与 $O(1)$ 流式推理逐位等价
```bash
python3 pulser_v6_mom.py     # 验证 Key-Addressed MoM v2 FP32 train===stream 及 2,000 干扰零遗忘测试
python3 pulser_v6_model.py   # 验证 18L 全模型等价性与 2K–16K Blackwell 吞吐
```

### 4.2 完整四阶段训练流程（对应 README 第 3 节）
1. **词表训练**：`python3 pulser_v6_train_tokenizer.py`（从零构建 65,536 `uint16` 双语 BPE 词表）。
2. **阶段 1–2（WSD 恒定主平台）**：`python3 pulser_v61mom_train.py --steps 124000 --bs 8 --seq-len 2048 --ga 4 --lr 5e-4`（单张 48 GB GPU 约 `15,600 tok/s`，支持 `STOP_AND_SAVE` 原子无损断点续训）。
3. **阶段 3（Plan-B 高质量黄金退火）**：`python3 pulser_v61mom_hq_cooldown.py --init-from <trunk_ckpt.pt> --steps 25000 --lr 5e-4 --min-lr 1.5e-5`（将网页占比降至 7%，引入 `zh_hq_stem_edu` + `Cosmopedia` + `FineMath` + AST Python）。
4. **阶段 4（精炼混合版 SFT）**：`python3 pulser_v61mom_sft.py --init-from <cooldown_best.pt> --steps 3000 --bs 2 --ga 16 --lr 3e-5`（Assistant-Only Loss Masking）。

> 历史 `Pulser v5 (335M)` 一键自检 `python3 quick_demo_train.py` 与 `e2mp_v5_web_qa.py` 仍完整保留于仓库根目录。
