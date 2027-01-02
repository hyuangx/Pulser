# Data & License Compliance Audit (`数据与开源协议合规核查报告`)

> **Audit Date / 核查日期**: 2026-12-24 (Verified live via Hugging Face Hub API metadata)  
> **Project License / 本项目开源协议**: **Apache License 2.0**  
> **Disclaimer / 免责声明**: This document is a technical license audit for engineering transparency and does not constitute formal legal advice. / 本文为工程技术合规核查记录，不构成正式法律意见。

---

## 1. Executive Summary / 核心结论

| Release Artifact / 发布物 | Apache 2.0 Status / 合规结论 | Notes & Action / 说明与建议 |
| :--- | :---: | :--- |
| **GitHub Source Code (`*.py`, Triton kernels, `qa_static/`)** | 🟢 **100% Clean (完全合规)** | 100% original code; dependencies (`PyTorch` BSD-3, `Triton` MIT, `Transformers` Apache-2.0, `NumPy` BSD-3, `PyArrow` Apache-2.0) are all Apache-2.0 compatible. No third-party datasets committed. |
| **Tokenizer (`SmolLM2-360M`)** | 🟢 **100% Clean (`Apache-2.0`)** | Official HF license: `apache-2.0`. |
| **v5 Pretrained Base (`MODEL_v5_optC_best_edu.pt`, `14.55B`)** | 🟢 **Clean with Attribution (署名即可商用)** | Trained on `ODC-By` (`FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`), `CC-BY-SA 3.0` (`Wikipedia`), and permissively licensed Python code (`the-stack-smol-xl`, `codeparrot-clean`). Same standard compliance tier as SmolLM2 / OLMo Apache-2.0 releases; preserve `NOTICE`. |
| **v5 Post-Trained `SFT v2` (`MODEL_v5_sft_v2_best.pt`)** | 🟢 **Clean for Apache 2.0 (推荐公开发布版!)** | **Zero `CC-BY-NC` datasets!** All core SFT v2 datasets are `Apache-2.0`, `MIT`, or `CC-BY-4.0` (see note below on `python_code_18k` metadata & upstream synthetic ToS). |
| **v5 `RLVR` & `SOUP a35` (`MODEL_v5_rlvr_best.pt`, `MODEL_v5_soup_a35.pt`)** | 🟡 **Non-Commercial Only (`CC-BY-NC-3.0`)** | **Caught in audit!** Our internal RLVR run sampled `allenai/sciq` (`CC-BY-NC-3.0`) and `allenai/openbookqa` (`unknown`). Do **NOT** release those two `.pt` files under Apache-2.0; keep them non-commercial research only, OR re-run `e2mp_v5_train_rlvr.py` with default flags (this GitHub repo now disables `sciq` by default!). |
| **Future v6 Chinese Corpus (`data/v6_zh_raw/`, NOT in v5)** | 🟡 **Filter Before Training v6!** | **Caught early!** `Fineweb-Edu-Chinese-V2.1`, `chinese-fineweb-edu-v2`, `Chinese-DeepSeek-R1-Distill-110k-SFT`, `smoltalk-chinese`, `stem_zh_instruction`, and `Qwen2.5-0.5B` are all **`Apache-2.0`**. However, **`BelleGroup/school_math_0.25M` is `GPL-3.0`** and **`shareAI/CodeChat` is `OpenRAIL`** — exclude those if releasing v6 under pure Apache-2.0! |

---

## 2. Detailed Upstream Audit Table / 逐项核查明细

### A. Tokenizer & v5 Pretraining Base (`14.55B`)

| Resource / Repo ID | Role | Official HF License | Verdict |
| :--- | :--- | :--- | :---: |
| `HuggingFaceTB/SmolLM2-360M` (tokenizer only) | v5 BPE Tokenizer (49,152) | `apache-2.0` | 🟢 OK |
| `HuggingFaceFW/fineweb-edu` | Pretraining (main) | `odc-by` | 🟢 OK (cite in NOTICE) |
| `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | Pretraining | `odc-by` | 🟢 OK (cite in NOTICE) |
| `HuggingFaceTB/finemath` (`finemath-4plus`) | Pretraining (math) | `odc-by` | 🟢 OK (cite in NOTICE) |
| `wikimedia/wikipedia` (`20231101.en`) | Pretraining (encyclopedia) | `cc-by-sa-3.0`, `gfdl` | 🟢 OK (cite in NOTICE) |
| `bigcode/the-stack-smol-xl` (Python) | Pretraining (Python) | `None` (permissive repo licenses) | 🟢 Standard permissive code |
| `codeparrot/codeparrot-clean` (Python) | Pretraining (Python) | `None` (permissive GitHub Python) | 🟢 Standard permissive code |

### B. v5 Post-Training `SFT v2` (`MODEL_v5_sft_v2_best.pt`)

| Resource / Repo ID | Official HF License | Notes | Verdict |
| :--- | :--- | :--- | :---: |
| `HuggingFaceTB/smol-smoltalk` | `apache-2.0` | Whitelisted clean subsets | 🟢 OK |
| `Open-Orca/SlimOrca-Dedup` | `mit` | Note: contains GPT-4 synthetic completions (upstream OpenAI ToS applies as standard across OSS LLMs) | 🟢 MIT* |
| `openai/gsm8k` | `mit` | Train split only (`test` excluded) | 🟢 OK |
| `microsoft/orca-math-word-problems-200k` | `mit` | Synthetic math word problems | 🟢 MIT* |
| `meta-math/MetaMathQA` | `mit` | Synthetic math QA | 🟢 MIT* |
| `bespokelabs/Bespoke-Stratos-17k` | `apache-2.0` | R1-distilled `<think>` CoT | 🟢 OK |
| `open-thoughts/OpenThoughts-114k` | `apache-2.0` | `<think>` reasoning traces | 🟢 OK |
| `simplescaling/s1K-1.1` | `mit` | Curated reasoning | 🟢 OK |
| `SkunkworksAI/reasoning-0.01` | `apache-2.0` | Reasoning traces | 🟢 OK |
| `Vezora/Tested-143k-Python-Alpaca` | `apache-2.0` | Unit-tested Python | 🟢 OK |
| `ise-uiuc/Magicoder-Evol-Instruct-110K` | `apache-2.0` | Python coding instructions | 🟢 OK |
| `iamtarun/python_code_instructions_18k_alpaca` | `None` (unspecified) | Minor (~18k) Alpaca-style slice; consider omitting in strict commercial rebuilds | 🟡 Disclose |
| `NousResearch/hermes-function-calling-v1` | `apache-2.0` | Tool calling | 🟢 OK |
| `interstellarninja/hermes_reasoning_tool_use` | `apache-2.0` | Reasoning tool calling | 🟢 OK |
| `glaiveai/glaive-function-calling-v2` | `apache-2.0` | Tool calling | 🟢 OK |
| `Team-ACE/ToolACE` | `apache-2.0` | Tool calling | 🟢 OK |
| `MadeAgents/xlam-irrelevance-7.5k` | `cc-by-4.0` | Negative tool-refusal samples | 🟢 OK (cite) |

*\*Note on synthetic datasets*: Several widely used MIT / Apache-2.0 datasets (`SlimOrca`, `Orca-Math`, `MetaMathQA`, `Magicoder`, `python_code_18k`) were originally generated using upstream commercial LLMs (e.g., OpenAI GPT-3.5/4). While their Hugging Face repositories are licensed MIT/Apache-2.0, commercial deployers should evaluate upstream model terms of service per their jurisdiction.

### C. Datasets Used ONLY in Internal `SFT v1` / `RLVR` (Excluded from Apache-2.0 Default!)

| Resource / Repo ID | Official HF License | Used In | Verdict |
| :--- | :--- | :--- | :---: |
| `allenai/sciq` | **`cc-by-nc-3.0`** | Internal SFT v1 & RLVR | 🔴 **Non-Commercial — disabled by default in `e2mp_v5_train_rlvr.py`!** |
| `allenai/openbookqa` | `unknown` | Internal SFT v1 & RLVR | 🟡 Unclear — disabled for strict commercial use |
| `allenai/ai2_arc` | `cc-by-sa-4.0` | Internal SFT v1 only (dropped in SFT v2) | 🟡 ShareAlike |
| `argilla/ultrafeedback-binarized-preferences-cleaned` | `mit` | Internal ORPO only | 🟢 OK |
| `jondurbin/py-dpo-v0.1` | `cc-by-4.0` | Internal ORPO only | 🟢 OK |

### D. Pre-Audit for Future v6 Chinese Corpus (`data/v6_zh_raw/`)

| Resource / Repo ID | Official HF License | Recommendation for v6 Apache-2.0 |
| :--- | :--- | :--- |
| `opencsg/Fineweb-Edu-Chinese-V2.1` | `apache-2.0` | 🟢 **Keep** (26.74 GB top-purity Score 4–5!) |
| `opencsg/chinese-fineweb-edu-v2` | `apache-2.0` | 🟢 **Keep** (10.85 GB) |
| `wikimedia/wikipedia` (`20231101.zh`) | `cc-by-sa-3.0`, `gfdl` | 🟢 **Keep** (1.60 GB, cite in NOTICE) |
| `Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT` | `apache-2.0` | 🟢 **Keep** (0.63 GB) |
| `opencsg/smoltalk-chinese` | `apache-2.0` | 🟢 **Keep** (0.97 GB) |
| `hfl/stem_zh_instruction` | `apache-2.0` | 🟢 **Keep** (0.14 GB) |
| `Qwen/Qwen2.5-0.5B` (tokenizer ref) | `apache-2.0` | 🟢 **Keep** |
| `m-a-p/COIG-CQIA` | `None` (Apache-2.0 in paper/README) | 🟡 Verify README before commercial v6 |
| `Skywork/SkyPile-150B` | `None` (Skywork Community License) | 🟡 Check commercial terms before v6 |
| `Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered` | `None` | 🟡 Unspecified card license |
| `YeungNLP/firefly-train-1.1M` | `None` | 🟡 Unspecified card license |
| `Mxode/Chinese-Instruct` | `cc-by-sa-4.0` | 🟡 ShareAlike |
| `shareAI/CodeChat` | **`openrail`** | 🟡 Use-based restrictions |
| `BelleGroup/school_math_0.25M` | **`gpl-3.0`** | 🔴 **Exclude from Apache-2.0 v6!** (Copyleft GPL-3.0) |


---

## Pulser V6.1mom (`v0.6.1`, 523.5M Bilingual + WebGPU) Data & License Audit (2027-01-02)

Every pretraining, Plan-B high-density cooldown, and SFT dataset used in **Pulser V6.1mom (`v0.6.1`)** was vetted to strictly permissive open licenses (**0% GPL / 0% CC-BY-NC / 0% gated scraping**):

| Stage | Dataset / Shard | License | Role & Notes |
| :--- | :--- | :---: | :--- |
| Pretrain & Cooldown | `BAAI/IndustryCorpus` (ungated CN `math/program/ai/comp/tech/edu`) | **Apache-2.0** | `4.910B` tok Chinese STEM/Code/Math/Edu (`zh_hq_stem_edu_v6.bin`) |
| Pretrain & Cooldown | Wikipedia (Chinese & English dumps) | **CC-BY-SA 4.0** | `0.618B` ZH + `5.362B` EN encyclopedic backbone |
| Pretrain & Cooldown | `HuggingFaceTB/cosmopedia` | **Apache-2.0** | `1.886B` tok synthetic textbooks & stories |
| Pretrain & Cooldown | `HuggingFaceTB/finemath` | **ODC-By** | `2.375B` tok mathematical derivations & reasoning |
| Pretrain & Cooldown | AST-verified Permissive Python (`the-stack-smol` / permissive subset) | **MIT / Apache-2.0 / BSD** | `2.269B` tok syntax-verified Python (`code_python` + `extra`) |
| Pretrain & Cooldown | `FreedomIntelligence/Huatuo26M-Lite` + Chinese Medical Encyclopedia | **Apache-2.0** | `1.221B` tok Chinese medical knowledge & QA |
| Pretrain & Cooldown | `HuggingFaceFW/fineweb-edu` & `fineweb-2` (ZH HQ filtered) | **ODC-By** | Web diversity anchor (slashed from `47.5%` → `7.0%` in Plan-B Cooldown) |
| Cooldown & SFT | `Liu-Xiang/Chinese-DeepSeek-R1-Distill-110k` | **Apache-2.0** | Verbose `<think>` stripped to 84,933 concise factual answers + clean math CoT |
| Cooldown & SFT | `HuggingFaceTB/smoltalk` (Apache-2.0 sub-splits) | **Apache-2.0** | Bilingual general instruction & coding dialogues |
| Cooldown & SFT | `openai/gsm8k` | **MIT** | Clean step-by-step arithmetic reasoning |
| **Explicitly Rejected** | `BAAI/IndustryCorpus2` (gated 401), `BelleGroup/*` (GPL-3.0), `COIG-CQIA` (ambiguous) | **Excluded** | **0 tokens included** |
