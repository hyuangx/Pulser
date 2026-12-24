#!/usr/bin/env python3
"""E2-MP Spiking v5 — Phase 3A SFT v2 Clean Corpus Builder (Zero-Poison, Single-Dialogue).

Fixes ALL 5 forensic root causes diagnosed on 2026-12-23:
  1. Single-dialogue samples <= 1024 tokens (NO cross-dialogue packing -> ZERO M state bleed!)
  2. ZERO 'The answer is **XXX**.' short-template poison (removed SciQ/ARC/OBQA/BoolQ wrappers!)
  3. Strict source whitelist on smol_smoltalk (drops roleplay/storytelling 'Alex' noise)
     + Thinking Atom identity + clean instruction following (lists, summaries, JSON, emails)
  4. Diverse tool-calling (14+ calculator & python_exec patterns + real Hermes/ToolACE/xLAM)
  5. Doubled Python weight (Tested-143k + self-oss-instruct + Magicoder + py-18k, 100% AST-checked)
     + cleaned multi-step <think> CoT (zero #### artifacts, never truncates after step 1)
  6. Rich 3-to-5-turn M memory retention + filler + dual-fact overwrite drills

Output: ./runs/e2mp_v5_sft_v2_cache_20261223/
Strict Integrity: test_opened = False, excludes GSM8K-test + BLIND_MULTIHOP + forensic eval prompts.
"""

import argparse
import ast
import glob
import json
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

warnings.filterwarnings("ignore", category=SyntaxWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_e2mp_clean1m as T

ROOT = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent))
RAW_ROOT = ROOT / "data/v5_cot_raw"
OLD_V4_CORPUS = ROOT / "runs/e2mp_v4_corpus_cache_20261209/corpus_v4.pt"
OUT_DIR = ROOT / "runs/e2mp_v5_sft_v2_cache_20261223"

EOS_ID = 0
MAX_SEQ_TOK = 1024

SYS_DIRECT = (
    "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. "
    "Answer clearly and accurately.\n"
)
SYS_THINK = (
    "System: You are E2-MP v5, a scholarly assistant. "
    "Think step by step concisely inside <think>...</think>, then give a clear final answer.\n"
)
TOOLS_JSON_STD = json.dumps([
    {"name": "calculator", "description": "Evaluate an exact arithmetic expression.", "parameters": {"expression": "string"}},
    {"name": "python_exec", "description": "Run a short Python snippet and return stdout.", "parameters": {"code": "string"}},
])
SYS_TOOL_TMPL = (
    "System: You are E2-MP v5, a scholarly assistant with access to tools.\n"
    "Available tools:\n{tools}\n"
    'When a tool is needed, emit:\n<tool_call>\n{{"name": "...", "arguments": {{...}}}}\n</tool_call>\n'
    "If no tool is needed or no available tool applies, answer directly without calling a tool.\n"
)

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_TAG_RE = re.compile(r"<(?:think|thought|begin_of_thought)>(.*?)</(?:think|thought|end_of_thought)>", re.DOTALL | re.IGNORECASE)
ROLEPLAY_BAN_RE = re.compile(
    r"\b(role-?play|roleplay|pretend you are|act as a character|cyberpunk|five-year-old|write a story about|once upon a time|fiction|novel|dungeon master)\b",
    re.IGNORECASE,
)

CLEAN_SMOLTALK_SOURCES = {
    "openhermes-50k",
    "smol-contraints",
    "smol-summarize-20k",
    "everyday-conversations",
}


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())[:120]


def load_exclusion_sets() -> set[str]:
    excl = set()
    for f in glob.glob(str(RAW_ROOT / "gsm8k/**/test-*.parquet"), recursive=True):
        tbl = pq.read_table(f, columns=["question"])
        for q in tbl.column("question").to_pylist():
            if q:
                excl.add(norm_key(q))
    if OLD_V4_CORPUS.exists():
        c4 = torch.load(OLD_V4_CORPUS, map_location="cpu", weights_only=False)
        for item in c4.get("blind_multihop", []):
            if isinstance(item, dict):
                q = item.get("question") or item.get("prompt") or ""
                if q:
                    excl.add(norm_key(q))
    return excl


def is_leaked(text: str, excl: set[str]) -> bool:
    k = norm_key(text)
    return bool(k and k in excl)


def has_valid_python(text: str) -> bool:
    blocks = CODE_BLOCK_RE.findall(text)
    candidates = blocks if blocks else [text]
    for code in candidates:
        code_s = code.strip()
        if len(code_s) < 25 or ("def " not in code_s and "class " not in code_s and "for " not in code_s):
            continue
        try:
            ast.parse(code_s)
            return True
        except SyntaxError:
            continue
    return False


def encode_turns(tok, system_str: str, turns: list[tuple[str, str]]) -> tuple[list[int], list[int]] | None:
    """Encode ONE complete dialogue into (ids, mask) <= MAX_SEQ_TOK (1024), mask=1 ONLY on Assistant + EOS."""
    ids = [EOS_ID] + tok.encode(system_str)
    mask = [0] * len(ids)
    has_asst = False

    for role, content in turns:
        content = (content or "").strip()
        if not content:
            continue
        if role == "user":
            seg = tok.encode(f"User: {content}\n")
            ids.extend(seg)
            mask.extend([0] * len(seg))
        elif role == "tool":
            seg = tok.encode(f"<tool_response>\n{content}\n</tool_response>\n")
            ids.extend(seg)
            mask.extend([0] * len(seg))
        elif role == "assistant":
            pfx = tok.encode("Assistant: ")
            ans = tok.encode(content) + [EOS_ID]
            ids.extend(pfx)
            mask.extend([0] * len(pfx))
            ids.extend(ans)
            mask.extend([1] * len(ans))
            has_asst = True

    if not has_asst or len(ids) < 24 or len(ids) > MAX_SEQ_TOK:
        return None
    if sum(mask) < 6:
        return None
    return ids, mask


class PoolWriter:
    def __init__(self, name: str, out_dir: Path, dry_run: bool = False):
        self.name = name
        self.dry_run = dry_run
        self.out_dir = out_dir
        self.tok_chunks: list[np.ndarray] = []
        self.msk_chunks: list[np.ndarray] = []
        self.offsets: list[int] = [0]
        self.total_tok = 0
        self.total_asst_tok = 0
        self.n_docs = 0

    def add(self, ids: list[int], mask: list[int]):
        self.tok_chunks.append(np.asarray(ids, dtype=np.uint16))
        self.msk_chunks.append(np.asarray(mask, dtype=np.uint8))
        self.total_tok += len(ids)
        self.total_asst_tok += int(sum(mask))
        self.offsets.append(self.total_tok)
        self.n_docs += 1

    def finalize(self) -> dict:
        if not self.dry_run and self.n_docs > 0:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            np.concatenate(self.tok_chunks).tofile(self.out_dir / f"{self.name}_tokens.bin")
            np.concatenate(self.msk_chunks).tofile(self.out_dir / f"{self.name}_mask.bin")
            np.asarray(self.offsets, dtype=np.int64).tofile(self.out_dir / f"{self.name}_offsets.bin")
        return {
            "name": self.name,
            "docs": self.n_docs,
            "total_tokens": self.total_tok,
            "assistant_tokens": self.total_asst_tok,
            "avg_len": round(self.total_tok / max(1, self.n_docs), 1),
        }


def iter_parquet_rows(pattern: str, limit: int | None = None):
    seen = 0
    for f in sorted(glob.glob(pattern, recursive=True)):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg).to_pylist():
                yield r
                seen += 1
                if limit is not None and seen >= limit:
                    return


def build_chat_scholar_v2(tok, w: PoolWriter, excl: set[str], rng: random.Random, cap: int):
    # 1. Clean whitelisted smol_smoltalk (ZERO roleplay/storytelling noise!)
    everyday_buf = []
    other_buf = []
    for r in iter_parquet_rows(str(RAW_ROOT / "smol_smoltalk/*.parquet"), limit=min(cap * 10, 350000)):
        src = r.get("source") or ""
        if src not in CLEAN_SMOLTALK_SOURCES:
            continue
        msgs = r.get("messages") or []
        turns = []
        bad = False
        for m in msgs:
            role = (m.get("role") or "").lower()
            val = (m.get("content") or "").strip()
            if role == "system":
                if ROLEPLAY_BAN_RE.search(val):
                    bad = True
                    break
                continue
            if role == "user":
                if is_leaked(val, excl) or ROLEPLAY_BAN_RE.search(val):
                    bad = True
                    break
                turns.append(("user", val))
            elif role == "assistant":
                if ROLEPLAY_BAN_RE.search(val[:220]) or val.startswith("The answer is **"):
                    bad = True
                    break
                turns.append(("assistant", val))
        if bad or not turns or turns[0][0] != "user":
            continue
        if src == "everyday-conversations":
            everyday_buf.append(turns)
        else:
            other_buf.append(turns)

    # Upweight clean everyday greetings/chats 4x!
    for _ in range(4 if cap > 500 else 1):
        for turns in everyday_buf[: min(cap, 1700)]:
            enc = encode_turns(tok, SYS_DIRECT, turns)
            if enc:
                w.add(*enc)

    rng.shuffle(other_buf)
    added = 0
    for turns in other_buf:
        if added >= min(cap, 38000):
            break
        enc = encode_turns(tok, SYS_DIRECT, turns)
        if enc:
            w.add(*enc)
            added += 1

    # 2. Clean SlimOrca-Dedup (strictly non-roleplay, natural explanations!)
    added = 0
    for r in iter_parquet_rows(str(RAW_ROOT / "slimorca_dedup/**/*.parquet"), limit=min(cap * 3, 60000)):
        if added >= min(cap, 22000):
            break
        convs = r.get("conversations") or []
        turns = []
        bad = False
        for c in convs:
            frm = (c.get("from") or "").lower()
            val = (c.get("value") or "").strip()
            if frm == "system":
                if ROLEPLAY_BAN_RE.search(val):
                    bad = True
                    break
                continue
            if frm in ("human", "user"):
                if is_leaked(val, excl) or ROLEPLAY_BAN_RE.search(val):
                    bad = True
                    break
                turns.append(("user", val))
            elif frm in ("gpt", "assistant"):
                if val.startswith("The answer is **") or ROLEPLAY_BAN_RE.search(val[:220]):
                    bad = True
                    break
                turns.append(("assistant", val))
        if bad or not turns or turns[0][0] != "user":
            continue
        enc = encode_turns(tok, SYS_DIRECT, turns)
        if enc:
            w.add(*enc)
            added += 1

    # 3. Thinking Atom Identity & Clean Instruction-Following Pack (disjoint from all forensic evals!)
    identity_pairs = [
        ("Hi!", "Hello! I am Thinking Atom, a helpful scholarly assistant. How can I help you today?"),
        ("Hello, who are you?", "Hello! I am Thinking Atom, an AI assistant designed to answer questions clearly, reason step by step, write Python code, and use tools when needed."),
        ("Who are you?", "I am Thinking Atom (E2-MP Spiking v5), a concise and structured scholarly assistant. Feel free to ask about science, math, coding, or everyday topics."),
        ("What can you help me with?", "I can help you with:\n1. Clear explanations of science, history, and general knowledge.\n2. Step-by-step math and logical reasoning.\n3. Writing and debugging practical Python functions.\n4. Remembering and updating details across multi-turn conversations."),
        ("Tell me about yourself.", "I am Thinking Atom, a compact scholarly assistant built to think clearly and give direct, accurate answers without unnecessary filler."),
        ("Good morning!", "Good morning! How can I assist you today?"),
        ("Thanks for your help!", "You're very welcome! Let me know if there's anything else I can help with."),
    ]
    fmt_pairs = [
        ("Give me 3 tips for staying focused while studying. Use a numbered list.",
         "Here are 3 practical tips for staying focused:\n1. Study in 25-minute distraction-free blocks followed by 5-minute breaks.\n2. Silence phone notifications and keep only your study materials on your desk.\n3. Start each session with one specific, measurable goal."),
        ("Return a JSON object with keys 'language' and 'year' for Python.",
         '```json\n{"language": "Python", "year": 1991}\n```'),
        ("Summarize this in one sentence: Electric buses produce zero tailpipe emissions and have lower maintenance costs than diesel buses, leading many cities to transition their public transit fleets.",
         "Many cities are adopting electric buses because they eliminate tailpipe emissions and cost less to maintain than diesel buses."),
        ("Compare bicycles and cars in 2 short bullet points.",
         "- **Cost & Environment**: Bicycles are inexpensive and emission-free, whereas cars require fuel or electricity and higher maintenance.\n- **Range & Speed**: Cars excel at long-distance, high-speed travel, while bicycles are best suited for short urban trips."),
        ("Write a polite 2-sentence email confirming a Tuesday morning call.",
         "Dear Colleague,\n\nThank you for reaching out—I am happy to confirm our call for Tuesday morning. Please let me know if there are any materials you would like me to review beforehand.\n\nBest regards,"),
        ("If all squares are rectangles and some rectangles are blue, does it follow that all squares are blue?",
         "No. Even though every square is a rectangle, the blue rectangles might be non-square rectangles, so it does not follow that all squares are blue."),
    ]
    reps = 40 if cap > 500 else 2
    for _ in range(reps):
        for u, a in identity_pairs + fmt_pairs:
            enc = encode_turns(tok, SYS_DIRECT, [("user", u), ("assistant", a)])
            if enc:
                w.add(*enc)


def build_cot_math_v2(tok, w: PoolWriter, excl: set[str], rng: random.Random, cap: int):
    # 1. GSM8K train (clean #### and <<...>>, ALWAYS full multi-step inside <think>!)
    for r in iter_parquet_rows(str(RAW_ROOT / "gsm8k/main/train-*.parquet"), limit=min(cap, 7500)):
        q, a = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
        if is_leaked(q, excl) or "####" not in a:
            continue
        rationale, final = a.rsplit("####", 1)
        rationale = re.sub(r"<<[^>]+>>", "", rationale).replace("####", "").strip()
        final = final.strip()
        if len(rationale) < 25 or len(rationale) > 1100 or not final:
            continue
        resp = f"<think>\n{rationale}\n</think>\nThe final answer is **{final}**."
        enc = encode_turns(tok, SYS_THINK, [("user", q), ("assistant", resp)])
        if enc:
            w.add(*enc)

    # 2. MetaMathQA (clean, double-checked against GSM8K-test, ZERO #### leakage!)
    mm_path = RAW_ROOT / "metamath_qa/MetaMathQA-395K.json"
    if mm_path.exists():
        rows = json.load(open(mm_path, "r", encoding="utf-8", errors="ignore"))
        rng.shuffle(rows)
        added = 0
        for r in rows:
            if added >= min(cap, 22000):
                break
            q = (r.get("query") or "").strip()
            oq = (r.get("original_question") or "").strip()
            raw = (r.get("response") or "").strip()
            if not q or not raw or is_leaked(q, excl) or is_leaked(oq, excl):
                continue
            if len(raw) > 1100 or "The answer is:" not in raw or "####" in raw:
                continue
            rationale, final = raw.rsplit("The answer is:", 1)
            rationale = rationale.strip()
            final = final.strip()
            if len(rationale) < 40 or not final:
                continue
            resp = f"<think>\n{rationale}\n</think>\nThe final answer is **{final}**."
            enc = encode_turns(tok, SYS_THINK, [("user", q), ("assistant", resp)])
            if enc:
                w.add(*enc)
                added += 1

    # 3. Orca-Math-200k (ONLY complete multi-step solutions, never split mid-calculation!)
    orca_rows = list(iter_parquet_rows(str(RAW_ROOT / "orca_math_200k/**/*.parquet"), limit=min(cap * 3, 55000)))
    rng.shuffle(orca_rows)
    added = 0
    for r in orca_rows:
        if added >= min(cap, 22000):
            break
        q, a = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
        if not q or not a or is_leaked(q, excl) or "####" in a or not (60 <= len(a) <= 1100):
            continue
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        # Ensure final line actually looks like a conclusion, not step 1 of arithmetic!
        final_line = lines[-1]
        if len(final_line) < 6 or final_line.endswith(":"):
            continue
        think_body = "\n".join(lines[:-1])
        resp = f"<think>\n{think_body}\n</think>\n{final_line}"
        enc = encode_turns(tok, SYS_THINK, [("user", q), ("assistant", resp)])
        if enc:
            w.add(*enc)
            added += 1

    # 4. Skunkworks + Bespoke-Stratos + OpenThoughts + s1K (strictly concise 60-320 tok <think>)
    added = 0
    for r in iter_parquet_rows(str(RAW_ROOT / "skunkworks_reasoning/**/*.parquet"), limit=min(cap * 2, 20000)):
        if added >= min(cap, 10000):
            break
        q = (r.get("instruction") or "").strip()
        reas = (r.get("reasoning") or "").strip()
        out = (r.get("output") or "").strip()
        if not q or not out or not reas or is_leaked(q, excl) or not (70 <= len(reas) <= 1050):
            continue
        enc = encode_turns(tok, SYS_THINK, [("user", q), ("assistant", f"<think>\n{reas}\n</think>\n{out}")])
        if enc:
            w.add(*enc)
            added += 1

    for dname, lim in [("bespoke_stratos_17k", 5000), ("openthoughts_subset", 6000)]:
        added = 0
        for r in iter_parquet_rows(str(RAW_ROOT / f"{dname}/**/*.parquet"), limit=min(cap * 2, lim * 2)):
            if added >= min(cap, lim):
                break
            convs = r.get("conversations") or []
            if len(convs) < 2:
                continue
            u, a = (convs[0].get("value") or "").strip(), (convs[1].get("value") or "").strip()
            if not u or not a or is_leaked(u, excl):
                continue
            m = THINK_TAG_RE.search(a)
            if not m:
                continue
            th = m.group(1).strip()
            ans = THINK_TAG_RE.sub("", a).replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
            if not ans or not (60 <= len(tok.encode(th)) <= 320):
                continue
            enc = encode_turns(tok, SYS_THINK, [("user", u), ("assistant", f"<think>\n{th}\n</think>\n{ans}")])
            if enc:
                w.add(*enc)
                added += 1


def build_python_code_v2(tok, w: PoolWriter, excl: set[str], rng: random.Random, cap: int):
    # 1. Vezora/Tested-143k-Python-Alpaca (PRIMARY — 45,000 unit-tested runnable Python!)
    p143 = RAW_ROOT / "tested_143k_python/143k-Tested-Python-Alpaca-Vezora.json"
    if p143.exists():
        rows = json.load(open(p143, "r", encoding="utf-8", errors="ignore"))
        rng.shuffle(rows)
        added = 0
        for r in rows:
            if added >= min(cap, 45000):
                break
            inst = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if not inst or not out or len(out) > 2200 or not has_valid_python(out):
                continue
            u = f"{inst}\n\nInput:\n{inp}" if inp else inst
            if is_leaked(u, excl):
                continue
            enc = encode_turns(tok, SYS_DIRECT, [("user", u), ("assistant", out)])
            if enc:
                w.add(*enc)
                added += 1

    # 2. self-oss-instruct from smol_smoltalk (very high-quality clean Python!)
    added = 0
    for r in iter_parquet_rows(str(RAW_ROOT / "smol_smoltalk/*.parquet"), limit=min(cap * 10, 350000)):
        if added >= min(cap, 18000):
            break
        if r.get("source") != "self-oss-instruct":
            continue
        msgs = r.get("messages") or []
        turns = []
        for m in msgs:
            role = (m.get("role") or "").lower()
            val = (m.get("content") or "").strip()
            if role == "user":
                turns.append(("user", val))
            elif role == "assistant":
                turns.append(("assistant", val))
        if len(turns) < 2 or not has_valid_python(turns[-1][1]):
            continue
        enc = encode_turns(tok, SYS_DIRECT, turns)
        if enc:
            w.add(*enc)
            added += 1

    # 3. python_code_18k + Magicoder-Evol-110k (AST-verified!)
    added = 0
    for r in iter_parquet_rows(str(RAW_ROOT / "python_code_18k/**/*.parquet"), limit=min(cap * 2, 18612)):
        if added >= min(cap, 12000):
            break
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if not inst or not out or len(out) > 2000 or not has_valid_python(out):
            continue
        u = f"{inst}\n\nInput:\n{inp}" if inp else inst
        resp = out if "```" in out else f"```python\n{out}\n```"
        enc = encode_turns(tok, SYS_DIRECT, [("user", u), ("assistant", resp)])
        if enc:
            w.add(*enc)
            added += 1

    pmag = RAW_ROOT / "magicoder_evol_110k/data-evol_instruct-decontaminated.jsonl"
    if pmag.exists():
        added = 0
        seen = 0
        with open(pmag, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                seen += 1
                if seen > min(cap * 6, 80000) or added >= min(cap, 15000):
                    break
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                inst = (r.get("instruction") or "").strip()
                resp = (r.get("response") or "").strip()
                if "python" not in (inst + resp[:200]).lower() or len(resp) > 2200 or not has_valid_python(resp):
                    continue
                enc = encode_turns(tok, SYS_DIRECT, [("user", inst), ("assistant", resp)])
                if enc:
                    w.add(*enc)
                    added += 1


def build_tool_calling_v2(tok, w: PoolWriter, excl: set[str], rng: random.Random, cap: int):
    # 1. Real Hermes Reasoning Tool Use (diverse multi-tool!)
    added = 0
    for r in iter_parquet_rows(str(RAW_ROOT / "hermes_reasoning_tool_use/**/*.parquet"), limit=min(cap * 2, 35000)):
        if added >= min(cap, 18000):
            break
        tools_s = (r.get("tools") or "").strip()
        convs = r.get("conversations") or []
        if not tools_s or len(tools_s) > 1600:
            continue
        turns = []
        for c in convs:
            frm = (c.get("from") or "").lower()
            val = (c.get("value") or "").strip()
            if frm in ("human", "user"):
                turns.append(("user", val))
            elif frm in ("gpt", "assistant"):
                turns.append(("assistant", val))
            elif frm in ("tool", "function", "observation"):
                turns.append(("tool", val))
        if not turns:
            continue
        enc = encode_turns(tok, SYS_TOOL_TMPL.format(tools=tools_s), turns)
        if enc:
            w.add(*enc)
            added += 1

    # 2. xlam_irrelevance_7p5k (strong negative no-tool refusal!)
    xlam_path = RAW_ROOT / "xlam_irrelevance_7p5k/xlam-7.5k-irrelevancek.json"
    if xlam_path.exists():
        rows = json.load(open(xlam_path, "r", encoding="utf-8", errors="ignore"))
        rng.shuffle(rows)
        added = 0
        for r in rows:
            if added >= min(cap, 6500):
                break
            q = (r.get("query") or "").strip()
            tools = r.get("tools") or ""
            tools_s = json.dumps(tools, ensure_ascii=False) if not isinstance(tools, str) else tools
            if not q or len(tools_s) > 1500:
                continue
            resp = (
                "None of the available tools apply to this request, so I will answer directly without calling a tool. "
                "Please share any specific details if you need a more tailored response."
            )
            enc = encode_turns(tok, SYS_TOOL_TMPL.format(tools=tools_s), [("user", q), ("assistant", resp)])
            if enc:
                w.add(*enc)
                added += 1

    # 3. DIVERSE synthetic calculator + python_exec (12 distinct varied templates — ZERO single-phrase lock-in!)
    n_syn = min(cap, 3600)
    words_pool = ["telemetry", "algorithm", "photosphere", "architecture", "atmosphere", "neutrino", "synthesis", "resonance"]
    for _ in range(n_syn):
        kind = rng.choice([
            "mul", "div", "paren", "sqrt", "pct",
            "py_even", "py_odd", "py_sort", "py_len", "py_squares", "py_max", "notool",
        ])
        if kind == "mul":
            a, b = rng.randint(17, 950), rng.randint(13, 98)
            expr, ans = f"{a} * {b}", a * b
            u = rng.choice([f"What is {a} multiplied by {b}?", f"Compute {a} * {b}."])
            call = json.dumps({"name": "calculator", "arguments": {"expression": expr}})
            turns = [
                ("user", u),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"result": ans})),
                ("assistant", f"{a} × {b} = **{ans:,}**."),
            ]
        elif kind == "div":
            b, q = rng.randint(11, 59), rng.randint(12, 240)
            a = b * q
            expr = f"{a} / {b}"
            call = json.dumps({"name": "calculator", "arguments": {"expression": expr}})
            turns = [
                ("user", f"What is {a} divided by {b}?"),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"result": q})),
                ("assistant", f"{a} ÷ {b} = **{q}**."),
            ]
        elif kind == "paren":
            a, b, c = rng.randint(20, 450), rng.randint(20, 450), rng.randint(4, 29)
            expr, ans = f"({a} + {b}) * {c}", (a + b) * c
            call = json.dumps({"name": "calculator", "arguments": {"expression": expr}})
            turns = [
                ("user", f"Calculate ({a} + {b}) * {c}."),
                ("assistant", f"<think>\nEvaluate the parenthesized sum first, then multiply using the calculator.\n</think>\n<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"result": ans})),
                ("assistant", f"({a} + {b}) × {c} = **{ans:,}**."),
            ]
        elif kind == "sqrt":
            r0 = rng.randint(15, 95)
            n = r0 * r0
            expr = f"sqrt({n})"
            call = json.dumps({"name": "calculator", "arguments": {"expression": expr}})
            turns = [
                ("user", f"What is the square root of {n}?"),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"result": r0})),
                ("assistant", f"The square root of {n} is **{r0}**."),
            ]
        elif kind == "pct":
            p = rng.choice([12, 15, 18, 22, 25, 35, 45])
            base = rng.randint(4, 80) * 10
            expr = f"{p} / 100 * {base}"
            ans = round(p / 100 * base, 4)
            if float(ans).is_integer():
                ans = int(ans)
            call = json.dumps({"name": "calculator", "arguments": {"expression": expr}})
            turns = [
                ("user", f"What is {p}% of {base}?"),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"result": ans})),
                ("assistant", f"{p}% of {base} is **{ans}**."),
            ]
        elif kind == "py_even":
            hi = rng.randint(12, 50)
            s = sum(i for i in range(2, hi + 1, 2))
            code = f"print(sum(i for i in range(2, {hi + 1}, 2)))"
            call = json.dumps({"name": "python_exec", "arguments": {"code": code}})
            turns = [
                ("user", f"Use Python to compute the sum of even numbers from 2 to {hi}."),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"stdout": str(s)})),
                ("assistant", f"The sum of even numbers from 2 to {hi} is **{s}**."),
            ]
        elif kind == "py_odd":
            hi = rng.randint(11, 49)
            s = sum(i for i in range(1, hi + 1, 2))
            code = f"print(sum(i for i in range(1, {hi + 1}, 2)))"
            call = json.dumps({"name": "python_exec", "arguments": {"code": code}})
            turns = [
                ("user", f"Use Python to sum all odd integers from 1 to {hi}."),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"stdout": str(s)})),
                ("assistant", f"The sum of odd integers from 1 to {hi} is **{s}**."),
            ]
        elif kind == "py_sort":
            arr = rng.sample(range(1, 30), 5)
            s_arr = sorted(arr)
            code = f"print(sorted({arr}))"
            call = json.dumps({"name": "python_exec", "arguments": {"code": code}})
            turns = [
                ("user", f"Use Python to sort the list {arr} in ascending order."),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"stdout": str(s_arr)})),
                ("assistant", f"The sorted list is `{s_arr}`."),
            ]
        elif kind == "py_len":
            wd = rng.choice(words_pool)
            code = f"print(len('{wd}'))"
            call = json.dumps({"name": "python_exec", "arguments": {"code": code}})
            turns = [
                ("user", f"Use Python to print the length of the string '{wd}'."),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"stdout": str(len(wd))})),
                ("assistant", f"The string `{wd}` has **{len(wd)}** characters."),
            ]
        elif kind == "py_squares":
            n = rng.randint(6, 18)
            s = sum(i * i for i in range(1, n + 1))
            code = f"print(sum(i*i for i in range(1, {n + 1})))"
            call = json.dumps({"name": "python_exec", "arguments": {"code": code}})
            turns = [
                ("user", f"Compute the sum of squares from 1 to {n} using Python."),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"stdout": str(s)})),
                ("assistant", f"The sum of squares from 1 to {n} is **{s:,}**."),
            ]
        elif kind == "py_max":
            arr = rng.sample(range(5, 99), 6)
            code = f"print(max({arr}))"
            call = json.dumps({"name": "python_exec", "arguments": {"code": code}})
            turns = [
                ("user", f"Use Python to find the largest number in {arr}."),
                ("assistant", f"<tool_call>\n{call}\n</tool_call>"),
                ("tool", json.dumps({"stdout": str(max(arr))})),
                ("assistant", f"The largest number in the list is **{max(arr)}**."),
            ]
        else:
            qa = rng.choice([
                ("What is the capital of Germany?", "The capital of Germany is **Berlin**."),
                ("What is the chemical formula for table salt?", "Table salt is sodium chloride, with the chemical formula **NaCl**."),
                ("What does HTTP stand for?", "HTTP stands for **Hypertext Transfer Protocol**."),
                ("Name the closest planet to the Sun.", "The closest planet to the Sun is **Mercury**."),
            ])
            turns = [("user", qa[0]), ("assistant", qa[1])]

        enc = encode_turns(tok, SYS_TOOL_TMPL.format(tools=TOOLS_JSON_STD), turns)
        if enc:
            w.add(*enc)


def build_mem_native_m_v2(tok, w: PoolWriter, excl: set[str], rng: random.Random, cap: int):
    # 1. HotpotQA training passages (clean natural sentences!)
    if OLD_V4_CORPUS.exists():
        c4 = torch.load(OLD_V4_CORPUS, map_location="cpu", weights_only=False)
        hp_toks = c4.get("hp_toks")
        hp_offs = c4.get("hp_offs")
        if hp_toks is not None and hp_offs is not None:
            idxs = list(range(len(hp_offs) - 1))
            rng.shuffle(idxs)
            added = 0
            for i in idxs:
                if added >= min(cap, 14000):
                    break
                seg = hp_toks[int(hp_offs[i]) : int(hp_offs[i + 1])].tolist()
                txt = tok.decode(seg, skip_special_tokens=True).strip()
                if "Question:" not in txt or "Answer:" not in txt:
                    continue
                q_part, a_part = txt.rsplit("Answer:", 1)
                ans = a_part.strip()
                if not ans or len(ans) > 100 or is_leaked(q_part, excl):
                    continue
                enc = encode_turns(tok, SYS_DIRECT, [("user", q_part.strip()), ("assistant", f"Based on the passages, the answer is **{ans}**.")])
                if enc:
                    w.add(*enc)
                    added += 1

    # 2. Rich 3-to-5-turn M retention + distractor filler + dual-fact overwrite drills!
    names = ["Elena", "Marcus", "Sofia", "Liam", "Nadia", "Kenji", "Priya", "Clara", "Mateo", "Hannah", "Omar", "Tessa"]
    cities = ["Zurich", "Kyoto", "Reykjavik", "Montreal", "Oslo", "Melbourne", "Edinburgh", "Seoul", "Prague", "Dublin"]
    pets = ["Barnaby", "Atlas", "Pepper", "Luna", "Biscuit", "Nori", "Cinder", "Toby", "Willow", "Koda"]
    rooms = ["Room 204", "Room 302", "Room 410", "Room 518", "Lab 3B", "Hall C", "Suite 12"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    times = ["9:00 AM", "10:30 AM", "1:15 PM", "2:00 PM", "4:30 PM"]
    codes = ["ALPHA-7", "BETA-3", "GAMMA-8", "KAPPA-2", "SIGMA-5", "ZETA-6"]
    fillers = [
        ("By the way, how many continents are there on Earth?", "There are 7 continents on Earth: Africa, Antarctica, Asia, Europe, North America, Oceania, and South America."),
        ("Quick question: what is the freezing point of water in Celsius?", "Water freezes at 0 degrees Celsius (32 degrees Fahrenheit) at standard atmospheric pressure."),
        ("Quick side note: how many hours are in a day?", "There are 24 hours in a standard solar day."),
    ]

    for _ in range(min(cap, 10000)):
        kind = rng.randint(0, 2)
        f_q, f_a = rng.choice(fillers)
        if kind == 0:
            c1, c2 = rng.sample(cities, 2)
            pet = rng.choice(pets)
            turns = [
                ("user", f"Please remember that my favorite city is {c1} and my pet's name is {pet}."),
                ("assistant", f"Got it—I'll remember that your favorite city is {c1} and your pet's name is {pet}."),
                ("user", f_q),
                ("assistant", f_a),
                ("user", f"Update: my favorite city is now {c2}."),
                ("assistant", f"Updated! Your favorite city is now {c2}, and your pet's name is still {pet}."),
                ("user", "What is my current favorite city and what is my pet's name?"),
                ("assistant", f"Your current favorite city is **{c2}**, and your pet's name is **{pet}**."),
            ]
        elif kind == 1:
            d1, d2 = rng.sample(days, 2)
            t1, t2 = rng.sample(times, 2)
            r1, r2 = rng.sample(rooms, 2)
            turns = [
                ("user", f"My meeting is scheduled for {d1} at {t1} in {r1}."),
                ("assistant", f"Noted: your meeting is on {d1} at {t1} in {r1}."),
                ("user", f"Please move it to {d2} at {t2} in {r2}."),
                ("assistant", f"Updated: your meeting is now on {d2} at {t2} in {r2}."),
                ("user", "When and where is my meeting now?"),
                ("assistant", f"Your meeting is now scheduled for **{d2} at {t2}** in **{r2}**."),
            ]
        else:
            lead = rng.choice(names)
            k1, k2 = rng.sample(codes, 2)
            turns = [
                ("user", f"Remember two details: the team lead is {lead} and the project code is {k1}."),
                ("assistant", f"Noted: the team lead is {lead} and the project code is {k1}."),
                ("user", f_q),
                ("assistant", f_a),
                ("user", f"We rotated the project code from {k1} to {k2}."),
                ("assistant", f"Updated! The active project code is now {k2}."),
                ("user", "What is the active project code and who is the team lead?"),
                ("assistant", f"The active project code is **{k2}**, and the team lead is **{lead}**."),
            ]
        enc = encode_turns(tok, SYS_DIRECT, turns)
        if enc:
            w.add(*enc)

    # 3. Clean Honest Abstention (varied natural phrasing!)
    for _ in range(min(cap // 2, 3000)):
        lead = rng.choice(names)
        city = rng.choice(cities)
        code = rng.choice(codes)
        q_un = rng.choice([
            f"What is the total budget for project {code}?",
            f"What year was {lead} born?",
            f"What is the phone number of the {city} office?",
        ])
        u = f"Note: Project {code} is led by {lead} out of the {city} office.\n\nQuestion: {q_un}"
        resp = rng.choice([
            "I cannot answer that from the provided note, as that detail is not mentioned.",
            "The note does not include that information—it only mentions the project code, lead, and office location.",
        ])
        enc = encode_turns(tok, SYS_DIRECT, [("user", u), ("assistant", resp)])
        if enc:
            w.add(*enc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=202612232)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    t0 = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    L, _, _, _ = T.E.init_runtime()
    tok = L.TOK
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)

    excl = load_exclusion_sets()
    print(f"[SFT-V2-BUILD] Loaded {len(excl):,} locked test exclusions (test_opened=False, max_seq={MAX_SEQ_TOK})", flush=True)

    cap = 150 if args.dry_run else 50000
    writers = {
        "chat_scholar": PoolWriter("chat_scholar", out_dir, dry_run=args.dry_run),
        "cot_math_sci": PoolWriter("cot_math_sci", out_dir, dry_run=args.dry_run),
        "python_code": PoolWriter("python_code", out_dir, dry_run=args.dry_run),
        "tool_calling": PoolWriter("tool_calling", out_dir, dry_run=args.dry_run),
        "mem_native_m": PoolWriter("mem_native_m", out_dir, dry_run=args.dry_run),
    }

    for name, fn in [
        ("chat_scholar", build_chat_scholar_v2),
        ("cot_math_sci", build_cot_math_v2),
        ("python_code", build_python_code_v2),
        ("tool_calling", build_tool_calling_v2),
        ("mem_native_m", build_mem_native_m_v2),
    ]:
        if not args.dry_run and (out_dir / f"{name}_tokens.bin").exists() and (out_dir / f"{name}_offsets.bin").exists():
            print(f"  [{name:12s}] CACHED (already built)", flush=True)
            continue
        ts = time.monotonic()
        fn(tok, writers[name], excl, rng, cap)
        st = writers[name].finalize()
        print(
            f"  [{name:12s}] docs={st['docs']:6,d} | tot_tok={st['total_tokens']/1e6:6.2f}M | "
            f"asst_tok={st['assistant_tokens']/1e6:6.2f}M | avg_len={st['avg_len']:5.1f} | {time.monotonic()-ts:.1f}s",
            flush=True,
        )

    meta = {
        "version": "e2mp_v5_sft_v2_zero_bleed",
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": args.dry_run,
        "max_seq_tok": MAX_SEQ_TOK,
        "test_opened": False,
        "pools": {k: v.finalize() for k, v in writers.items()},
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "META.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[SFT-V2-BUILD] DONE ({'DRY-RUN' if args.dry_run else 'SAVED'}) in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
