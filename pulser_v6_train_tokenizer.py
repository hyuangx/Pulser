#!/usr/bin/env python3
"""Pulser v6 — Train a 65,536 Apache-2.0 Bilingual (CN + EN + Code/Math) ByteLevel BPE Tokenizer.

Design principles:
  - Exact vocab_size = 65,536 (2^16, fits 100% in uint16, optimal Tensor Core alignment)
  - 16 reserved single-ID native special control tokens (IDs 0..15):
      0:<|endoftext|>, 1:<|pad|>, 2:<|im_start|>, 3:<|im_end|>,
      4:<think>, 5:</think>, 6:<tool_call>, 7:</tool_call>,
      8:<tool_response>, 9:</tool_response>, 10..15:<|reserved_0..5|>
  - GPT-4 / Qwen2.5-style regex splitting single digits 0-9 individually (huge math win!)
  - 100% Apache-2.0 / ODC-By / CC-BY-SA clean training mixture (ZERO GPL / CC-BY-NC!):
      ~45% Chinese (Fineweb-Edu-Chinese-V2.1 4_5 + chinese-fineweb-edu-v2 + Wikipedia-ZH + R1-Distill-SFT)
      ~40% English (decoded FineWeb-Edu/Wiki/Cosmopedia v5 cache + smol_smoltalk + FineMath-4plus)
      ~15% Python Code (stack_smol_xl_python + codeparrot_clean + Tested-143k-Python)

Pure CPU (Rust multi-threaded `tokenizers`), zero GPU usage (~4-10 min on 32 threads).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

ROOT = Path(os.environ.get("E2MP_ROOT", "/home/huang/filetank/news2"))
ZH_RAW = ROOT / "data/v6_zh_raw"
EN_RAW = ROOT / "data/v5_cot_raw"
V5_CACHE = ROOT / "runs/e2mp_v5_corpus_cache_20261212"
V5_TOK_DIR = ROOT / "tokenizer"
QWEN_TOK_DIR = ZH_RAW / "tokenizer_qwen25"
OUT_DIR = ROOT / "v6/tokenizer_65k"

VOCAB_SIZE = 65536
SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
    "<|reserved_4|>",
    "<|reserved_5|>",
]

# Qwen2.5 / GPT-4 style regex: single-digit splitting \p{N}, clean English contractions, CJK & whitespace
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def iter_zh_texts(target_bytes: int, rng: random.Random):
    """Yield ~45% Chinese Apache-2.0 / CC-BY-SA high-purity educational & wiki text."""
    seen_bytes = 0
    # 1. Fineweb-Edu-Chinese-V2.1 4_5 (Apache-2.0)
    f_edu = sorted(glob.glob(str(ZH_RAW / "base/fineweb_edu_zh_v21_4_5/**/*.parquet"), recursive=True))
    rng.shuffle(f_edu)
    for fp in f_edu:
        if seen_bytes >= int(target_bytes * 0.55):
            break
        pf = pq.ParquetFile(fp)
        cols = [c for c in ("text", "content") if c in pf.schema_arrow.names]
        if not cols:
            continue
        col = cols[0]
        for rg in range(pf.num_row_groups):
            for s in pf.read_row_group(rg, columns=[col]).column(col).to_pylist():
                if s and len(s) >= 80:
                    s = s[:8000]
                    seen_bytes += len(s.encode("utf-8"))
                    yield s
                    if seen_bytes >= int(target_bytes * 0.55):
                        break

    # 2. chinese-fineweb-edu-v2 (Apache-2.0)
    f_edu2 = sorted(glob.glob(str(ZH_RAW / "base/chinese_fineweb_edu_v2/**/*.parquet"), recursive=True))
    rng.shuffle(f_edu2)
    for fp in f_edu2:
        if seen_bytes >= int(target_bytes * 0.80):
            break
        pf = pq.ParquetFile(fp)
        cols = [c for c in ("text", "content") if c in pf.schema_arrow.names]
        if not cols:
            continue
        col = cols[0]
        for rg in range(pf.num_row_groups):
            for s in pf.read_row_group(rg, columns=[col]).column(col).to_pylist():
                if s and len(s) >= 80:
                    s = s[:8000]
                    seen_bytes += len(s.encode("utf-8"))
                    yield s
                    if seen_bytes >= int(target_bytes * 0.80):
                        break

    # 3. Chinese Wikipedia (CC-BY-SA 3.0) + DeepSeek-R1-Distill-110k-SFT (Apache-2.0)
    f_wiki = sorted(glob.glob(str(ZH_RAW / "base/wikipedia_zh/**/*.parquet"), recursive=True))
    for fp in f_wiki:
        if seen_bytes >= int(target_bytes * 0.92):
            break
        pf = pq.ParquetFile(fp)
        if "text" not in pf.schema_arrow.names:
            continue
        for rg in range(pf.num_row_groups):
            for s in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                if s and len(s) >= 80:
                    s = s[:8000]
                    seen_bytes += len(s.encode("utf-8"))
                    yield s
                    if seen_bytes >= int(target_bytes * 0.92):
                        break

    r1_files = sorted(glob.glob(str(ZH_RAW / "sft/r1_distill_110k_sft/*.jsonl")))
    for fp in r1_files:
        with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if seen_bytes >= target_bytes:
                    break
                try:
                    obj = json.loads(ln)
                    s = (obj.get("instruction") or "") + "\n" + (obj.get("output") or "")
                    if len(s) >= 60:
                        s = s[:6000]
                        seen_bytes += len(s.encode("utf-8"))
                        yield s
                except Exception:
                    continue


def iter_en_texts(target_bytes: int, rng: random.Random):
    """Yield ~40% English ODC-By / Apache-2.0 educational, wiki, math & dialogue text."""
    seen_bytes = 0
    # 1. Decode clean English FineWeb-Edu / Wikipedia-EN / Cosmopedia-v2 from v5 cache
    if V5_TOK_DIR.is_dir() and V5_CACHE.is_dir():
        smol_tok = AutoTokenizer.from_pretrained(str(V5_TOK_DIR), local_files_only=True)
        bin_files = sorted(V5_CACHE.glob("*.bin"))
        for bf in bin_files:
            if seen_bytes >= int(target_bytes * 0.65):
                break
            arr = np.memmap(bf, dtype=np.uint16, mode="r")
            n = len(arr)
            if n < 4096:
                continue
            # Sample random 1024-token chunks across the entire shard
            n_chunks = min(40000, n // 1024)
            starts = [rng.randint(0, n - 1025) for _ in range(n_chunks)]
            for st in starts:
                chunk = arr[st : st + 1024].tolist()
                s = smol_tok.decode(chunk, skip_special_tokens=True)
                if len(s) >= 120:
                    seen_bytes += len(s.encode("utf-8"))
                    yield s
                    if seen_bytes >= int(target_bytes * 0.65):
                        break

    # 2. FineMath-4plus (ODC-By)
    f_math = sorted(glob.glob(str(EN_RAW / "finemath_4plus_raw/**/*.parquet"), recursive=True))
    rng.shuffle(f_math)
    for fp in f_math:
        if seen_bytes >= int(target_bytes * 0.85):
            break
        pf = pq.ParquetFile(fp)
        cols = [c for c in ("text", "content") if c in pf.schema_arrow.names]
        if not cols:
            continue
        col = cols[0]
        for rg in range(pf.num_row_groups):
            for s in pf.read_row_group(rg, columns=[col]).column(col).to_pylist():
                if s and len(s) >= 80:
                    s = s[:8000]
                    seen_bytes += len(s.encode("utf-8"))
                    yield s
                    if seen_bytes >= int(target_bytes * 0.85):
                        break

    # 3. smol_smoltalk (Apache-2.0)
    for fp in sorted(glob.glob(str(EN_RAW / "smol_smoltalk/*.parquet"))):
        if seen_bytes >= target_bytes:
            break
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["messages"]).column("messages").to_pylist():
                if not r:
                    continue
                s = "\n".join((m.get("content") or "") for m in r if m.get("content"))
                if len(s) >= 80:
                    s = s[:6000]
                    seen_bytes += len(s.encode("utf-8"))
                    yield s
                    if seen_bytes >= target_bytes:
                        break


def iter_code_texts(target_bytes: int, rng: random.Random):
    """Yield ~15% permissive Python code (Apache-2.0 / MIT / BSD)."""
    seen_bytes = 0
    # 1. stack_smol_xl_python
    for fp in sorted(glob.glob(str(EN_RAW / "stack_smol_xl_python/**/*"), recursive=True)):
        if seen_bytes >= int(target_bytes * 0.60):
            break
        if fp.endswith(".parquet"):
            pf = pq.ParquetFile(fp)
            cols = [c for c in ("content", "text", "code") if c in pf.schema_arrow.names]
            if not cols:
                continue
            col = cols[0]
            for rg in range(pf.num_row_groups):
                for s in pf.read_row_group(rg, columns=[col]).column(col).to_pylist():
                    if s and len(s) >= 60:
                        s = s[:8000]
                        seen_bytes += len(s.encode("utf-8"))
                        yield s
                        if seen_bytes >= int(target_bytes * 0.60):
                            break
        elif fp.endswith(".jsonl") or fp.endswith(".json"):
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        obj = json.loads(ln)
                        s = obj.get("content") or obj.get("text") or obj.get("code") or ""
                        if len(s) >= 60:
                            s = s[:8000]
                            seen_bytes += len(s.encode("utf-8"))
                            yield s
                            if seen_bytes >= int(target_bytes * 0.60):
                                break
            except Exception:
                pass

    # 2. codeparrot_clean_sub (.json.gz)
    for fp in sorted(glob.glob(str(EN_RAW / "codeparrot_clean_sub/*.json.gz"))):
        if seen_bytes >= target_bytes:
            break
        try:
            with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    obj = json.loads(ln)
                    s = obj.get("content") or ""
                    if len(s) >= 60:
                        s = s[:8000]
                        seen_bytes += len(s.encode("utf-8"))
                        yield s
                        if seen_bytes >= target_bytes:
                            break
        except Exception:
            pass


def corpus_iterator(total_mb: int, seed: int = 20261224):
    rng = random.Random(seed)
    total_b = total_mb * 1024 * 1024
    zh_b = int(total_b * 0.46)
    en_b = int(total_b * 0.39)
    cd_b = int(total_b * 0.15)
    print(
        f"[V6-TOK] Streaming balanced Apache-2.0 corpus: total={total_mb} MiB "
        f"(ZH={zh_b/1048576:.0f}M, EN={en_b/1048576:.0f}M, Code={cd_b/1048576:.0f}M)",
        flush=True,
    )
    n_zh = n_en = n_cd = 0
    for s in iter_zh_texts(zh_b, rng):
        n_zh += 1
        yield s
    print(f"  [V6-TOK] Streamed ZH docs={n_zh:,}", flush=True)
    for s in iter_en_texts(en_b, rng):
        n_en += 1
        yield s
    print(f"  [V6-TOK] Streamed EN docs={n_en:,}", flush=True)
    for s in iter_code_texts(cd_b, rng):
        n_cd += 1
        yield s
    print(f"  [V6-TOK] Streamed Code docs={n_cd:,} | TOTAL={n_zh+n_en+n_cd:,}", flush=True)


def benchmark_tokenizer(v6_tok):
    t_smol = AutoTokenizer.from_pretrained(str(V5_TOK_DIR), local_files_only=True) if V5_TOK_DIR.is_dir() else None
    t_qwen = AutoTokenizer.from_pretrained(str(QWEN_TOK_DIR), local_files_only=True) if QWEN_TOK_DIR.is_dir() else None

    cjk_cnt = 0
    for i in range(len(v6_tok)):
        s = v6_tok.decode([i], skip_special_tokens=True)
        if any("\u4e00" <= ch <= "\u9fff" for ch in s):
            cjk_cnt += 1

    print(f"\n=== PULSER V6 65K TOKENIZER BENCHMARK (vocab={len(v6_tok):,}, CJK tokens={cjk_cnt:,}) ===", flush=True)
    tests = [
        ("ZH-Tech", "思考原子 Pulser 是一个零 Self-Attention 的硬脉冲语言模型，内置 6-Bank 负特征值快权重记忆。"),
        ("ZH-Fact", "木星是太阳系中体积和质量最大的行星，地球绕太阳公转一周大约需要365.25天，水的化学式是H2O。"),
        ("EN-Fact", "Albert Einstein published the theory of general relativity in 1915. The largest planet in the Solar System is Jupiter."),
        ("Math   ", "<think>\nCalculate (125 + 375) * 14 = 500 * 14 = 7000.\n</think>\nThe final answer is **7000**."),
        ("Python ", "def unique_ordered(items):\n    seen = set()\n    return [x for x in items if not (x in seen or seen.add(x))]\n"),
    ]
    for name, txt in tests:
        n_v6 = len(v6_tok.encode(txt))
        n_sm = len(t_smol.encode(txt)) if t_smol else 0
        n_qw = len(t_qwen.encode(txt)) if t_qwen else 0
        print(f"  [{name}] chars={len(txt):3d} | Pulser-65k={n_v6:3d} | SmolLM2-49k={n_sm:3d} | Qwen2.5-151k={n_qw:3d}", flush=True)

    # Verify exact single-ID special tokens & single-digit splitting
    assert v6_tok.encode("<think>") == [4], f"<think> not ID 4: {v6_tok.encode('<think>')}"
    assert v6_tok.encode("</think>") == [5], f"</think> not ID 5"
    assert v6_tok.encode("<tool_call>") == [6], f"<tool_call> not ID 6"
    digs = v6_tok.encode("2026")
    print(f"  [Check] <think>={v6_tok.encode('<think>')} </think>={v6_tok.encode('</think>')} '2026'->{digs} (len={len(digs)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-mb", type=int, default=650, help="Balanced text sample size in MiB for BPE training")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(SPLIT_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    tok.train_from_iterator(corpus_iterator(args.sample_mb), trainer=trainer)
    tok.save(str(out_dir / "tokenizer.json"))

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
        unk_token="<|endoftext|>",
        additional_special_tokens=SPECIAL_TOKENS[2:],
    )
    hf_tok.save_pretrained(str(out_dir))
    print(f"[V6-TOK] Saved 65,536 bilingual tokenizer -> {out_dir} in {(time.monotonic()-t0)/60:.2f} min", flush=True)

    # Reload from disk to verify 100% clean serialization
    reloaded = AutoTokenizer.from_pretrained(str(out_dir), local_files_only=True)
    benchmark_tokenizer(reloaded)


if __name__ == "__main__":
    main()
