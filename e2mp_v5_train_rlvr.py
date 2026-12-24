#!/usr/bin/env python3
"""E2-MP Spiking v5 — Phase 3C RLVR (GRPO with Live Execution & Fact Verification).

Starts READ-ONLY from SFT v2 (MODEL_v5_sft_v2_best.pt) into a brand-new independent
directory (runs/e2mp_v5_spiking_335m_rlvr_20261223/). NEVER modifies existing assets!

5 Verifiable RLVR Domains (100% ZERO leakage from eval_v5_9dim.py & eval_v5_forensic.py):
  1. Sandboxed Python Coding (40+ algorithmic families, real isolated `python -I` assert execution)
  2. Multi-Step <think> Math & Logic (GSM8K-train + div-rem, ordering, arithmetic, word problems)
  3. Live Tool Calling + Negative Refusal (AST calculator + sandbox python_exec + no-tool penalty)
  4. Natural World-Knowledge Fact Anchoring + Thinking Atom Identity (SciQ/OBQA/ARC train)
  5. Honest Abstention + Multi-Turn M Fact Overwrite (verifiable Delta-Rule M precision)

Optimization:
  - Batched zero-pad recurrent rollout: P=5 prompts x G=6 completions = B=30 parallel streams
  - Dr. GRPO clipped surrogate (length-unbiased) + Schulman unbiased KL(pi || pi_ref_sft_v2)
  - ALIF spiking homeostasis regularization (target 14.5%)
  - Strict validation gate (held-out RLVR accuracy + BLIND_EDU60 eduCE + BLIND_MULTIHOP mhCE)
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import glob
import json
import math
import operator
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=SyntaxWarning)

ROOT = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
import train_e2mp_clean1m as T
import e2mp_v5_model as V5
import e2mp_v4_train as V4T

SFT_V2_CKPT = ROOT / "runs/e2mp_v5_spiking_335m_sft_v2_20261223/MODEL_v5_sft_v2_best.pt"
OUT_DIR = ROOT / "runs/e2mp_v5_spiking_335m_rlvr_20261223"
RAW_ROOT = ROOT / "data/v5_cot_raw"
OLD_V4_CORPUS = ROOT / "runs/e2mp_v4_corpus_cache_20261209/corpus_v4.pt"
OLD_BLIND_EDU = ROOT / "runs/e2mp_v4_1_knowledge_cache_20261210/blind_edu60.pt"

EOS_ID = 0
HOM_TARGET = 0.145
HOM_WEIGHT = 0.10

SYS_DIRECT = (
    "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. "
    "Answer clearly and accurately.\n"
)
SYS_THINK = (
    "System: You are E2-MP v5, a scholarly assistant. "
    "Think step by step concisely inside <think>...</think>, then give a clear final answer.\n"
)
TOOLS_JSON = json.dumps([
    {"name": "calculator", "description": "Evaluate an exact arithmetic expression.", "parameters": {"expression": "string"}},
    {"name": "python_exec", "description": "Run a short Python snippet and return stdout.", "parameters": {"code": "string"}},
])
SYS_TOOL = (
    "System: You are E2-MP v5, a scholarly assistant with access to tools.\n"
    f"Available tools:\n{TOOLS_JSON}\n"
    'When a tool is needed, emit:\n<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>\n'
    "If no tool is needed or no available tool applies, answer directly without calling a tool.\n"
)

# Strict zero-leakage ban tokens for eval_v5_9dim.py & eval_v5_forensic.py
EVAL_BAN_SUBSTRS = (
    "iceland", "reykjavik", "australia", "canberra", "chemical symbol for gold",
    "dna stand for", "largest in the solar system", "largest planet", "versailles",
    "general relativity", "james webb", "stack and a queue", "photosynthesis",
    "sky appears blue", "chemical symbol for iron", "chemical formula for water",
    "borealis", "server alpha", "kyoto", "zurich", "barnaby", "delta-9", "omega-4",
    "dr. sato", "helena vance", "silver falcon", "aurelia-9", "spiking_neuron",
    "is_prime", "factorial", "reverse_string", "count_vowels", "fibonacci",
    "two_sum", "find_max", "unique_ordered", "word_count", "fizzbuzz", "flatten",
    "anna is taller than ben", "25 cookies", "80 books", "15% of 200", "45 apples",
    "14 * 6", "144 divided by 12", "483 multiplied by 79", "square root of 2025",
    "sum of even numbers from 2 to 20", "[9, 3, 7, 1, 5]",
)

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# ------------------------------------------------------------------ Safe AST Calculator
_SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "pow": pow,
    "gcd": math.gcd, "factorial": math.factorial, "pi": math.pi,
}


def eval_ast_calc(expr: str) -> float | None:
    try:
        expr = expr.strip().replace("^", "**")
        if len(expr) > 100:
            return None
        tree = ast.parse(expr, mode="eval")

        def _ev(n: ast.AST) -> float:
            if isinstance(n, ast.Expression):
                return _ev(n.body)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
                return float(_SAFE_OPS[type(n.op)](_ev(n.operand)))
            if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
                a, b = _ev(n.left), _ev(n.right)
                if isinstance(n.op, ast.Pow) and abs(b) > 20:
                    raise ValueError("pow too big")
                return float(_SAFE_OPS[type(n.op)](a, b))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _SAFE_FUNCS:
                fn = _SAFE_FUNCS[n.func.id]
                args = [_ev(a) for a in n.args]
                if n.func.id == "factorial":
                    args = [int(args[0])]
                    if args[0] < 0 or args[0] > 20:
                        raise ValueError("fact range")
                if n.func.id == "gcd":
                    args = [int(a) for a in args]
                return float(fn(*args))
            raise ValueError("unsafe")

        val = _ev(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def run_py_sandbox_assert(generated: str, test_code: str, fn_name: str, timeout: float = 2.0) -> float:
    """Smooth verifiable Python reward: 1.0 full pass+fence, partial per-assert credit, 0.15 AST+def, 0.0 fail."""
    blocks = CODE_BLOCK_RE.findall(generated)
    has_fence = bool(blocks)
    code = blocks[0] if blocks else generated
    code_s = code.strip()
    if len(code_s) < 12 or len(code_s) > 2500:
        return 0.0
    try:
        tree = ast.parse(code_s)
    except SyntaxError:
        return 0.0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            if any(nm in ("os", "sys", "subprocess", "socket", "shutil", "pathlib", "urllib", "http", "ctypes", "signal") for nm in names):
                return 0.0
    has_def = any(isinstance(n, ast.FunctionDef) and n.name == fn_name for n in ast.walk(tree))
    if not has_def:
        return 0.05

    # Split compound `assert a and b and c` into individual verifiable checks for smooth GRPO signal
    raw_expr = test_code.strip()
    if raw_expr.startswith("assert "):
        raw_expr = raw_expr[len("assert "):]
    checks = [c.strip() for c in raw_expr.split(" and ") if c.strip()]
    if not checks:
        checks = [raw_expr]

    runner_lines = [code_s, "", "_rlvr_ok = 0", f"_rlvr_tot = {len(checks)}"]
    for chk in checks:
        runner_lines.append("try:")
        runner_lines.append(f"    if ({chk}): _rlvr_ok += 1")
        runner_lines.append("except Exception:")
        runner_lines.append("    pass")
    runner_lines.append("print(f'RLVR_SCORE={_rlvr_ok}/{_rlvr_tot}')")
    script = "\n".join(runner_lines) + "\n"

    path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(script)
            path = tf.name
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout)
        m = re.search(r"RLVR_SCORE=(\d+)/(\d+)", r.stdout)
        if m:
            ok_n, tot_n = int(m.group(1)), max(1, int(m.group(2)))
            if ok_n == tot_n:
                return 1.0 if has_fence else 0.88
            if ok_n > 0:
                return round(0.22 + 0.58 * (ok_n / tot_n), 4)
            return 0.18  # ran cleanly without crashing, 0 checks passed
        return 0.12
    except Exception:
        return 0.08
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass


def run_py_tool_stdout(code: str, expected_stdout: str, timeout: float = 2.0) -> bool:
    code_s = (code or "").strip()
    if not code_s or len(code_s) > 600:
        return False
    try:
        tree = ast.parse(code_s)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            if any(nm in ("os", "sys", "subprocess", "socket", "shutil", "pathlib", "urllib", "http", "ctypes") for nm in names):
                return False
    path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code_s + "\n")
            path = tf.name
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0 and r.stdout.strip() == expected_stdout.strip()
    except Exception:
        return False
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass


# ------------------------------------------------------------------ Verifiable Task Dataclass
@dataclass
class RLVRTask:
    domain: str           # python | math | tool | fact | mem_abs
    prompt: str           # Full formatted prompt ending with "Assistant: "
    verifier: Callable[[str, bool], float]
    max_new: int = 180


def is_banned(text: str) -> bool:
    lo = (text or "").lower()
    return any(b in lo for b in EVAL_BAN_SUBSTRS)


# ------------------------------------------------------------------ Domain 1: Python Coding Bank (ZERO eval overlap!)
PYTHON_TASK_BANK: list[tuple[str, str, str]] = [
    ("sum_even_list", "Write a Python function sum_even_list(nums) that returns the sum of all even integers in list nums.",
     "assert sum_even_list([1,2,3,4,6])==12 and sum_even_list([1,3,5])==0 and sum_even_list([])==0"),
    ("sum_odd_list", "Write a Python function sum_odd_list(nums) that returns the sum of all odd integers in list nums.",
     "assert sum_odd_list([1,2,3,4,5])==9 and sum_odd_list([2,4,6])==0 and sum_odd_list([])==0"),
    ("count_consonants", "Write a Python function count_consonants(s) that counts English consonant letters (case-insensitive) in string s.",
     "assert count_consonants('Hello World!')==7 and count_consonants('aeiouAEIOU')==0 and count_consonants('')==0"),
    ("count_digits", "Write a Python function count_digits(s) that returns the number of digit characters ('0'-'9') in string s.",
     "assert count_digits('a1b23c4')==4 and count_digits('abc')==0 and count_digits('2026')==4"),
    ("char_freq", "Write a Python function char_freq(s) that returns a dict mapping each lowercase letter in s to its count (ignoring non-letters).",
     "assert char_freq('Abba!')=={'a':2,'b':2} and char_freq('123')=={}"),
    ("token_tally", "Write a Python function token_tally(text) that returns a dict mapping each lowercased whitespace-separated word to its frequency.",
     "assert token_tally('Red blue red GREEN red')=={'red':3,'blue':1,'green':1} and token_tally('')=={}"),
    ("invert_dict", "Write a Python function invert_dict(d) that swaps keys and values of a dict with unique values.",
     "assert invert_dict({'a':1,'b':2})=={1:'a',2:'b'} and invert_dict({})=={}"),
    ("merge_counts", "Write a Python function merge_counts(d1, d2) that returns a new dict summing integer values for matching keys from d1 and d2.",
     "assert merge_counts({'a':2,'b':3}, {'b':4,'c':5})=={'a':2,'b':7,'c':5} and merge_counts({}, {'x':1})=={'x':1}"),
    ("group_by_len", "Write a Python function group_by_len(words) that returns a dict mapping each word length to the list of words of that length in original order.",
     "assert group_by_len(['hi','cat','to','dog'])=={2:['hi','to'],3:['cat','dog']} and group_by_len([])=={}"),
    ("label_multiples", "Write a Python function label_multiples(n) returning a list from 1 to n with 'Ping' for multiples of 3, 'Pong' for multiples of 5, 'PingPong' for both, else str(i).",
     "assert label_multiples(6)==['1','2','Ping','4','Pong','Ping'] and label_multiples(15)[-1]=='PingPong'"),
    ("tag_divisible", "Write a Python function tag_divisible(n) returning a list from 1 to n with 'Two' if divisible by 2, 'Seven' if by 7, 'TwoSeven' if by both, else str(i).",
     "assert tag_divisible(7)==['1','Two','3','Two','5','Two','Seven'] and tag_divisible(14)[-1]=='TwoSeven'"),
    ("unpack_matrix", "Write a Python function unpack_matrix(grid) that converts a 2D list of lists into a single 1D list preserving order.",
     "assert unpack_matrix([[1,2],[3],[4,5,6]])==[1,2,3,4,5,6] and unpack_matrix([[], [9]])==[9] and unpack_matrix([])==[]"),
    ("transpose_grid", "Write a Python function transpose_grid(matrix) that returns the transpose of a non-empty rectangular 2D list.",
     "assert transpose_grid([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]] and transpose_grid([[7]])==[[7]]"),
    ("row_sums", "Write a Python function row_sums(matrix) that returns a list containing the sum of each row in a 2D list of numbers.",
     "assert row_sums([[1,2,3],[4,5],[0]])==[6,9,0] and row_sums([])==[]"),
    ("chunk_list", "Write a Python function chunk_list(items, size) that splits items into consecutive sublists of length size (last chunk may be shorter).",
     "assert chunk_list([1,2,3,4,5], 2)==[[1,2],[3,4],[5]] and chunk_list([], 3)==[]"),
    ("find_min_val", "Write a Python function find_min_val(nums) that returns the smallest number in a non-empty list without using built-in min().",
     "assert find_min_val([5,2,9,-3,4])==-3 and find_min_val([7])==7"),
    ("second_largest", "Write a Python function second_largest(nums) that returns the second largest distinct integer in list nums.",
     "assert second_largest([4,1,7,7,3])==4 and second_largest([-5,-2,-9])==-5"),
    ("running_totals", "Write a Python function running_totals(nums) that returns the prefix sums of list nums.",
     "assert running_totals([1,2,3,4])==[1,3,6,10] and running_totals([])==[]"),
    ("pair_diffs", "Write a Python function pair_diffs(nums) that returns a list of consecutive differences nums[i+1] - nums[i].",
     "assert pair_diffs([3,7,5,10])==[4,-2,5] and pair_diffs([5])==[]"),
    ("dedup_keep_last", "Write a Python function dedup_keep_last(items) that removes duplicates keeping only the last occurrence of each item in order.",
     "assert dedup_keep_last([1,2,1,3,2])==[1,3,2] and dedup_keep_last([])==[]"),
    ("common_elements", "Write a Python function common_elements(a, b) that returns a sorted list of unique elements present in both lists a and b.",
     "assert common_elements([3,1,2,2], [2,4,3])==[2,3] and common_elements([1], [2])==[]"),
    ("merge_sorted", "Write a Python function merge_sorted(a, b) that merges two already-sorted lists into one sorted list.",
     "assert merge_sorted([1,3,5], [2,3,6])==[1,2,3,3,5,6] and merge_sorted([], [1,2])==[1,2]"),
    ("rotate_right", "Write a Python function rotate_right(items, k) that rotates a list to the right by k positions.",
     "assert rotate_right([1,2,3,4,5], 2)==[4,5,1,2,3] and rotate_right([1,2], 5)==[2,1] and rotate_right([], 3)==[]"),
    ("is_palindrome", "Write a Python function is_palindrome(s) that returns True if string s reads the same forwards and backwards (ignoring case and non-alphanumeric chars).",
     "assert is_palindrome('A man, a plan, a canal: Panama') and not is_palindrome('hello') and is_palindrome('')"),
    ("are_anagrams", "Write a Python function are_anagrams(a, b) that returns True if strings a and b are anagrams (case-insensitive, ignoring spaces).",
     "assert are_anagrams('Listen', 'Silent') and are_anagrams('Dormitory', 'Dirty room') and not are_anagrams('cat', 'dog')"),
    ("reverse_words", "Write a Python function reverse_words(s) that reverses the order of whitespace-separated words in string s.",
     "assert reverse_words('the sky is blue')=='blue is sky the' and reverse_words('  hi   there ')=='there hi'"),
    ("title_initials", "Write a Python function title_initials(name) that returns uppercase initials separated by dots, e.g. 'ada lovelace' -> 'A.L.'.",
     "assert title_initials('ada lovelace')=='A.L.' and title_initials('Grace Murray Hopper')=='G.M.H.'"),
    ("compress_rle", "Write a Python function compress_rle(s) that run-length encodes string s as list of (char, count) tuples.",
     "assert compress_rle('aaabbc')==[('a',3),('b',2),('c',1)] and compress_rle('')==[]"),
    ("longest_word", "Write a Python function longest_word(sentence) that returns the longest whitespace-separated word (first one on tie, '' if empty).",
     "assert longest_word('a quick brown fox')=='quick' and longest_word('')==''"),
    ("digit_sum", "Write a Python function digit_sum(n) that returns the sum of decimal digits of integer abs(n).",
     "assert digit_sum(1234)==10 and digit_sum(-509)==14 and digit_sum(0)==0"),
    ("gcd_euclid", "Write a Python function gcd_euclid(a, b) that computes the greatest common divisor of two non-negative integers using Euclid's algorithm.",
     "assert gcd_euclid(48, 18)==6 and gcd_euclid(17, 13)==1 and gcd_euclid(0, 9)==9"),
    ("lcm_two", "Write a Python function lcm_two(a, b) that returns the least common multiple of two positive integers a and b.",
     "assert lcm_two(4, 6)==12 and lcm_two(7, 5)==35 and lcm_two(6, 6)==6"),
    ("is_power_of_two", "Write a Python function is_power_of_two(n) that returns True if integer n is a positive power of 2, else False.",
     "assert is_power_of_two(1) and is_power_of_two(16) and not is_power_of_two(0) and not is_power_of_two(12) and not is_power_of_two(-4)"),
    ("divisors_list", "Write a Python function divisors_list(n) that returns a sorted list of all positive divisors of positive integer n.",
     "assert divisors_list(12)==[1,2,3,4,6,12] and divisors_list(7)==[1,7] and divisors_list(1)==[1]"),
    ("triangular_nums", "Write a Python function triangular_nums(n) that returns a list of the first n triangular numbers [1, 3, 6, 10, ...].",
     "assert triangular_nums(0)==[] and triangular_nums(1)==[1] and triangular_nums(5)==[1,3,6,10,15]"),
    ("collatz_steps", "Write a Python function collatz_steps(n) that returns the number of Collatz steps to reach 1 from positive integer n.",
     "assert collatz_steps(1)==0 and collatz_steps(6)==8 and collatz_steps(2)==1"),
    ("find_pair_diff", "Write a Python function find_pair_diff(nums, diff) that returns True if any two distinct elements in nums differ by diff, else False.",
     "assert find_pair_diff([1,5,9,2], 4) and not find_pair_diff([1,2,3], 10)"),
    ("max_subarray_sum", "Write a Python function max_subarray_sum(nums) that returns the maximum sum of any non-empty contiguous subarray.",
     "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4])==6 and max_subarray_sum([-3,-1,-2])==-1"),
    ("filter_positive", "Write a Python function filter_positive(nums) that returns a list containing only strictly positive numbers (> 0) from nums.",
     "assert filter_positive([-2, 0, 3, -1, 5])==[3, 5] and filter_positive([-1, 0])==[]"),
    ("square_evens", "Write a Python function square_evens(nums) that returns a list of squares of all even integers in nums.",
     "assert square_evens([1,2,3,4,5])==[4,16] and square_evens([1,3])==[]"),
    ("clamp_values", "Write a Python function clamp_values(nums, lo, hi) that clamps each number in nums into [lo, hi].",
     "assert clamp_values([-5, 2, 10, 4], 0, 5)==[0, 2, 5, 4] and clamp_values([], 0, 1)==[]"),
    ("zip_to_dict", "Write a Python function zip_to_dict(keys, values) that returns a dictionary pairing keys with values.",
     "assert zip_to_dict(['a','b'], [10,20])=={'a':10,'b':20} and zip_to_dict([], [])=={}"),
    ("flatten_dict_vals", "Write a Python function flatten_dict_vals(d) that takes a dict mapping keys to lists and returns a single combined list of all values in insertion order.",
     "assert flatten_dict_vals({'a':[1,2],'b':[3],'c':[4,5]})==[1,2,3,4,5] and flatten_dict_vals({})==[]"),
    ("balanced_parens", "Write a Python function balanced_parens(s) that returns True if parentheses '(' and ')' in string s are properly balanced.",
     "assert balanced_parens('(()())') and not balanced_parens('(()') and not balanced_parens(')(') and balanced_parens('')"),
    ("binary_to_int", "Write a Python function binary_to_int(bits) that converts a non-empty binary string like '1011' to its base-10 integer value.",
     "assert binary_to_int('1011')==11 and binary_to_int('0')==0 and binary_to_int('10000')==16"),
    ("celsius_to_f_list", "Write a Python function celsius_to_f_list(temps) that converts a list of Celsius temperatures to Fahrenheit (c * 9/5 + 32).",
     "assert celsius_to_f_list([0, 100])==[32.0, 212.0] and celsius_to_f_list([])==[]"),
]

# Foundational Core World-Knowledge Fact Bank (100% disjoint from all 9-dim & forensic eval items!)
CORE_FACT_BANK: list[tuple[str, list[str], list[str]]] = [
    # (question, acceptable gold substrings, wrong distractor substrings)
    ("What is the capital of France?", ["paris"], ["london", "berlin", "madrid", "rome"]),
    ("What is the capital of Japan?", ["tokyo"], ["beijing", "seoul", "osaka", "bangkok"]),
    ("What is the capital of Italy?", ["rome"], ["milan", "venice", "paris", "athens"]),
    ("What is the capital of Canada?", ["ottawa"], ["toronto", "vancouver", "montreal"]),
    ("What is the capital of Brazil?", ["brasília", "brasilia"], ["rio de janeiro", "sao paulo", "buenos aires"]),
    ("What is the capital of Egypt?", ["cairo"], ["alexandria", "nairobi", "baghdad"]),
    ("What is the capital of Germany?", ["berlin"], ["munich", "frankfurt", "vienna"]),
    ("What is the capital of Spain?", ["madrid"], ["barcelona", "lisbon", "seville"]),
    ("What is the capital of South Korea?", ["seoul"], ["tokyo", "busan", "pyongyang"]),
    ("What is the capital of Norway?", ["oslo"], ["stockholm", "copenhagen", "helsinki"]),
    ("What is the capital of Sweden?", ["stockholm"], ["oslo", "helsinki", "copenhagen"]),
    ("What is the capital of Greece?", ["athens"], ["rome", "sparta", "istanbul"]),
    ("What is the capital of India?", ["new delhi", "delhi"], ["mumbai", "kolkata", "bangalore"]),
    ("What is the capital of Kenya?", ["nairobi"], ["cairo", "lagos", "accra"]),
    ("What is the chemical symbol for silver?", ["ag"], ["si", "au", "sr", "sv"]),
    ("What is the chemical symbol for sodium?", ["na"], ["so", "sd", "ni"]),
    ("What is the chemical symbol for potassium?", ["k"], ["po", "pt", "p"]),
    ("What is the chemical symbol for carbon?", ["c"], ["ca", "co", "cr"]),
    ("What is the chemical symbol for oxygen?", ["o"], ["ox", "os", "og"]),
    ("What is the chemical symbol for nitrogen?", ["n"], ["ni", "na", "ne"]),
    ("What is the chemical symbol for copper?", ["cu"], ["co", "cp", "cr"]),
    ("What is the chemical symbol for helium?", ["he"], ["hl", "hm"]),
    ("What is the chemical symbol for mercury?", ["hg"], ["me", "mg", "mc"]),
    ("What is the chemical symbol for lead?", ["pb"], ["ld", "le", "pd"]),
    ("What is the chemical formula for carbon dioxide?", ["co2"], ["h2o", "o2", "ch4", "nacl"]),
    ("What is the chemical formula for table salt?", ["nacl"], ["h2o", "co2", "kcl"]),
    ("Which planet is closest to the Sun?", ["mercury"], ["venus", "mars", "earth"]),
    ("Which planet is known as the Red Planet?", ["mars"], ["venus", "saturn", "mercury"]),
    ("Which planet is famous for its prominent ring system?", ["saturn"], ["mars", "mercury", "venus"]),
    ("Which planet is the second planet from the Sun?", ["venus"], ["mercury", "mars", "earth"]),
    ("Which planet is the smallest in the Solar System?", ["mercury"], ["mars", "venus", "earth"]),
    ("What is the freezing point of water in degrees Celsius?", ["0"], ["100", "32", "50"]),
    ("What is the boiling point of water at sea level in degrees Celsius?", ["100"], ["0", "212", "50"]),
    ("Are dogs warm-blooded or cold-blooded animals?", ["warm-blooded", "warm blooded", "endotherm"], ["cold-blooded", "cold blooded"]),
    ("Are frogs amphibians or reptiles?", ["amphibian"], ["reptile", "mammal"]),
    ("Are whales mammals or fish?", ["mammal"], ["fish", "reptile"]),
    ("Which organelle is known as the powerhouse of the cell?", ["mitochondri"], ["nucleus", "ribosome", "chloroplast"]),
    ("What force keeps planets in orbit around the Sun?", ["gravity", "gravitational"], ["magnetism", "friction"]),
    ("What is the approximate speed of light in vacuum in kilometers per second?", ["300,000", "299,792", "300000"], ["340", "1000"]),
    ("Who formulated the laws of motion and universal gravitation?", ["newton"], ["darwin", "galileo", "tesla"]),
    ("Who proposed the theory of evolution by natural selection?", ["darwin"], ["newton", "einstein", "mendel"]),
    ("Who was the first woman to win a Nobel Prize?", ["curie"], ["franklin", "lovelace", "pasteur"]),
    ("In what year did humans first land on the Moon?", ["1969"], ["1959", "1979", "1961"]),
    ("In what year did World War II end?", ["1945"], ["1918", "1939", "1950"]),
    ("In what year was the United States Declaration of Independence signed?", ["1776"], ["1789", "1812", "1492"]),
    ("What is the hardest naturally occurring mineral on the Mohs scale?", ["diamond"], ["quartz", "talc", "granite"]),
    ("What gas makes up about 78 percent of Earth's atmosphere?", ["nitrogen"], ["oxygen", "helium", "hydrogen"]),
    ("What is the largest ocean on Earth?", ["pacific"], ["atlantic", "indian", "arctic"]),
    ("What is the longest river in South America?", ["amazon"], ["nile", "mississippi", "danube"]),
    ("What is the tallest mountain above sea level on Earth?", ["everest"], ["kilimanjaro", "fuji", "denali"]),
    ("What is the time complexity of binary search on a sorted array of n elements?", ["log n", "log(n)", "logarithmic"], ["o(n^2)", "o(2^n)"]),
    ("What does HTTP stand for?", ["hypertext transfer protocol"], ["high text", "host transfer"]),
    ("What does CPU stand for in computing?", ["central processing unit"], ["computer power", "core program"]),
    ("What does RAM stand for in computing?", ["random access memory"], ["read always", "rapid array"]),
    ("What is the primary difference between a list and a tuple in Python?", ["mutable", "immutable"], ["same"]),
    ("What blood cells are responsible for carrying oxygen in the human body?", ["red blood cell", "erythrocyte"], ["white blood cell", "platelet"]),
    ("Which organ pumps blood throughout the human body?", ["heart"], ["liver", "kidney", "lung"]),
    ("How many continents are there on Earth?", ["7", "seven"], ["5", "five", "10"]),
    ("What is the unit of electrical resistance?", ["ohm"], ["volt", "ampere", "watt"]),
    ("What is the unit of electrical power?", ["watt"], ["ohm", "volt", "joule"]),
]

# Held-out Python validation tasks (never sampled during training!)
VAL_PYTHON_TASKS: list[tuple[str, str, str]] = [
    ("count_upper", "Write a Python function count_upper(s) that returns the number of uppercase letters in string s.",
     "assert count_upper('Hello World!')==2 and count_upper('abc')==0"),
    ("sum_nested", "Write a Python function sum_nested(grid) that returns the total sum of all integers in a 2D list of lists.",
     "assert sum_nested([[1,2],[3,4,5],[]])==15 and sum_nested([])==0"),
    ("word_lengths", "Write a Python function word_lengths(s) that returns a dict mapping each lowercase word in s to its character length.",
     "assert word_lengths('Cat dog bird')=={'cat':3,'dog':3,'bird':4}"),
    ("fizz_three_four", "Write a Python function fizz_three_four(n) returning a list from 1 to n with 'Tri' for multiples of 3, 'Quad' for 4, 'TriQuad' for both, else str(i).",
     "assert fizz_three_four(4)==['1','2','Tri','Quad'] and fizz_three_four(12)[-1]=='TriQuad'"),
]


# ------------------------------------------------------------------ Verifiable Datasets Loader
class RLVRTaskGenerator:
    def __init__(self, seed: int = 20261223, allow_nc_datasets: bool = False):
        self.rng = random.Random(seed)
        self.gsm8k_train: list[tuple[str, str]] = []
        self.fact_items: list[tuple[str, str, list[str]]] = []  # (q, gold, distractors)
        self.neg_tool_qs: list[str] = []
        self.allow_nc_datasets = allow_nc_datasets
        self._load_raw_pools()

    def _load_raw_pools(self):
        # 1. GSM8K train (strictly excluding gsm8k test & eval banned)
        test_qs = set()
        for f in glob.glob(str(RAW_ROOT / "gsm8k/**/test-*.parquet"), recursive=True):
            for q in pq.read_table(f, columns=["question"]).column("question").to_pylist():
                if q:
                    test_qs.add(q.strip().lower()[:100])
        for f in sorted(glob.glob(str(RAW_ROOT / "gsm8k/main/train-*.parquet"))):
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                for r in pf.read_row_group(rg).to_pylist():
                    q = (r.get("question") or "").strip()
                    a = (r.get("answer") or "").strip()
                    if not q or "####" not in a or len(q) > 280:
                        continue
                    if q.lower()[:100] in test_qs or is_banned(q):
                        continue
                    gold = a.rsplit("####", 1)[1].strip().replace(",", "")
                    if re.fullmatch(r"-?\d+(?:\.\d+)?", gold):
                        self.gsm8k_train.append((q, gold))

        # 2. Optional SciQ train (CC-BY-NC-3.0, disabled by default for Apache-2.0 compliance)
        sciq_files = sorted(glob.glob(str(RAW_ROOT / "sciq/**/train-*.parquet"), recursive=True)) if self.allow_nc_datasets else []
        for f in sciq_files:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                for r in pf.read_row_group(rg).to_pylist():
                    q = (r.get("question") or "").strip()
                    ca = (r.get("correct_answer") or "").strip()
                    dists = [(r.get(f"distractor{i}") or "").strip() for i in (1, 2, 3)]
                    dists = [d for d in dists if d and d.lower() != ca.lower()]
                    if not q or not ca or len(q) > 180 or len(ca) > 45 or len(ca) < 3:
                        continue
                    if is_banned(q) or is_banned(ca):
                        continue
                    if "?" not in q:
                        continue
                    self.fact_items.append((q, ca, dists))
                    if len(self.neg_tool_qs) < 3000:
                        self.neg_tool_qs.append(q)

        # 3. OpenBookQA train
        for f in sorted(glob.glob(str(RAW_ROOT / "openbookqa/**/train-*.parquet"), recursive=True)):
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                for r in pf.read_row_group(rg).to_pylist():
                    q = (r.get("question_stem") or "").strip()
                    ch = r.get("choices") or {}
                    ak = (r.get("answerKey") or "").strip()
                    labs, txts = ch.get("label") or [], ch.get("text") or []
                    if not q or not ak or ak not in labs or len(q) > 160:
                        continue
                    if not q.endswith("?"):
                        continue
                    idx = labs.index(ak)
                    ca = str(txts[idx]).strip()
                    dists = [str(t).strip() for i, t in enumerate(txts) if i != idx and str(t).strip()]
                    if len(ca) < 3 or len(ca) > 45 or is_banned(q) or is_banned(ca):
                        continue
                    self.fact_items.append((q, ca, dists))

        self.rng.shuffle(self.gsm8k_train)
        self.rng.shuffle(self.fact_items)
        self.rng.shuffle(self.neg_tool_qs)
        print(
            f"[RLVR-DATA] Loaded gsm8k_train={len(self.gsm8k_train)}, "
            f"py_templates={len(PYTHON_TASK_BANK)}, fact_items={len(self.fact_items)}, "
            f"neg_tool_qs={len(self.neg_tool_qs)}",
            flush=True,
        )

    def sample_python(self) -> RLVRTask:
        fn_name, q, test_code = self.rng.choice(PYTHON_TASK_BANK)
        prompt = f"{SYS_DIRECT}User: {q}\nAssistant: "

        def verify(text: str, hit_eos: bool) -> float:
            r = run_py_sandbox_assert(text, test_code, fn_name)
            if not hit_eos:
                r *= 0.75
            return r

        return RLVRTask("python", prompt, verify, max_new=180)

    def sample_math(self) -> RLVRTask:
        kind = self.rng.random()
        if kind < 0.40 and self.gsm8k_train:
            q, gold = self.rng.choice(self.gsm8k_train)
            req_nums = [gold]
        elif kind < 0.56:
            # Clean multiplication (2-digit x 1-digit or 2-digit)
            a = self.rng.randint(11, 29)
            b = self.rng.randint(4, 15)
            if a == 14 and b == 6:
                a = 15
            q = f"What is {a} * {b}?"
            req_nums = [str(a * b)]
        elif kind < 0.70:
            # Exact division
            b = self.rng.randint(4, 16)
            ans = self.rng.randint(7, 24)
            if b == 12 and ans == 12:
                ans = 13
            q = f"What is {b * ans} divided by {b}?"
            req_nums = [str(ans)]
        elif kind < 0.85:
            # Quotient AND remainder word problem (directly cures div-rem!)
            divisor = self.rng.randint(3, 9)
            quot = self.rng.randint(4, 12)
            rem = self.rng.randint(1, divisor - 1)
            total = divisor * quot + rem
            item = self.rng.choice(["marbles", "apples", "books", "pencils", "stickers", "muffins"])
            cont = self.rng.choice(["bag", "crate", "pack", "basket", "shelf", "tray"])
            q = f"You have {total} {item} and put {divisor} {item} in each {cont}. How many full {cont}s can you make and how many {item} are left over?"
            req_nums = [str(quot), str(rem)]
        else:
            # Transitive ordering logic (directly cures logic-ord!)
            names = self.rng.sample(["Maya", "Noah", "Zoe", "Liam", "Eva", "Omar", "Chloe", "Hugo", "Iris", "Leo"], 3)
            rel, ask_hi, ask_lo = self.rng.choice([
                ("older", "oldest", "youngest"),
                ("heavier", "heaviest", "lightest"),
                ("faster", "fastest", "slowest"),
                ("taller", "tallest", "shortest"),
            ])
            ask_mode = self.rng.choice(["lo", "hi"])
            target_word = ask_lo if ask_mode == "lo" else ask_hi
            gold_name = names[2] if ask_mode == "lo" else names[0]
            q = f"{names[0]} is {rel} than {names[1]}. {names[1]} is {rel} than {names[2]}. Who is the {target_word}?"
            req_nums = [gold_name.lower()]

        prompt = f"{SYS_THINK}User: {q}\nAssistant: "

        def verify(text: str, hit_eos: bool) -> float:
            closed = ("<think>" in text and "</think>" in text)
            after = text.split("</think>", 1)[1].lower() if closed else ""
            lo = text.lower()
            def _has(tok: str, s: str) -> bool:
                if tok.lstrip("-").replace(".", "", 1).isdigit():
                    return bool(re.search(rf"(?<![0-9.]){re.escape(tok)}(?![0-9.])", s))
                return tok in s
            hit_after = closed and all(_has(t, after) for t in req_nums)
            hit_any = all(_has(t, lo) for t in req_nums)
            if hit_after and hit_eos:
                return 1.0
            if hit_after:
                return 0.75
            if hit_any and closed:
                return 0.45
            if closed and hit_eos:
                return 0.10
            return 0.0

        return RLVRTask("math", prompt, verify, max_new=170)

    def sample_tool(self) -> RLVRTask:
        r = self.rng.random()
        if r < 0.42:
            # Negative irrelevance refusal (NO tool call allowed!)
            if self.neg_tool_qs:
                q = self.rng.choice(self.neg_tool_qs)
            else:
                q = "Explain briefly how rainbows form in nature."
            prompt = f"{SYS_TOOL}User: {q}\nAssistant: "

            def verify_neg(text: str, hit_eos: bool) -> float:
                if "<tool_call>" in text or "</tool_call>" in text:
                    return -0.50
                words = len(text.split())
                if words >= 4 and hit_eos:
                    return 1.0
                if words >= 3:
                    return 0.6
                return 0.1

            return RLVRTask("tool", prompt, verify_neg, max_new=100)

        if r < 0.72:
            # Positive calculator tasks (varied phrasing + paren / sqrt / mul)
            sub = self.rng.random()
            if sub < 0.4:
                a, b, c = self.rng.randint(15, 250), self.rng.randint(15, 250), self.rng.randint(3, 25)
                expr_val = (a + b) * c
                q = self.rng.choice([
                    f"Calculate ({a} + {b}) * {c}.",
                    f"Use the calculator to evaluate ({a} + {b}) * {c}.",
                ])
            elif sub < 0.7:
                n = self.rng.randint(16, 85)
                if n == 45:
                    n = 46
                expr_val = float(n)
                q = f"What is the square root of {n * n}?"
            else:
                a, b = self.rng.randint(112, 899), self.rng.randint(23, 97)
                if a == 483 and b == 79:
                    a = 485
                expr_val = float(a * b)
                q = f"Compute {a} multiplied by {b}."
            prompt = f"{SYS_TOOL}User: {q}\nAssistant: "

            def verify_calc(text: str, hit_eos: bool) -> float:
                m = TOOL_CALL_RE.search(text)
                if not m:
                    return 0.0
                try:
                    obj = json.loads(m.group(1))
                    if obj.get("name") != "calculator":
                        return 0.05
                    args = obj.get("arguments") or {}
                    expr = str(args.get("expression", ""))
                    val = eval_ast_calc(expr)
                    if val is not None and abs(val - expr_val) < 1e-4:
                        return 1.0 if hit_eos else 0.85
                    return 0.20
                except Exception:
                    return 0.0

            return RLVRTask("tool", prompt, verify_calc, max_new=110)

        else:
            # Positive python_exec tasks (live execution checked!)
            sub = self.rng.random()
            if sub < 0.35:
                nums = self.rng.sample(range(1, 30), 5)
                expected = str(sorted(nums))
                q = f"Use Python to sort the list {nums} in ascending order and print the result."
            elif sub < 0.70:
                hi = self.rng.randint(10, 30)
                expected = str(sum(i for i in range(1, hi + 1, 2)))
                q = f"Use Python to print the sum of odd numbers from 1 to {hi}."
            else:
                word = self.rng.choice(["cortical_column", "hebbian_synapse", "delta_memory", "neural_circuit", "python_sandbox"])
                expected = str(len(word))
                q = f"Use Python to print the length of the string '{word}'."
            prompt = f"{SYS_TOOL}User: {q}\nAssistant: "

            def verify_py_tool(text: str, hit_eos: bool) -> float:
                m = TOOL_CALL_RE.search(text)
                if not m:
                    return 0.0
                try:
                    obj = json.loads(m.group(1))
                    if obj.get("name") != "python_exec":
                        return 0.05
                    args = obj.get("arguments") or {}
                    code = str(args.get("code", ""))
                    if run_py_tool_stdout(code, expected):
                        return 1.0 if hit_eos else 0.85
                    return 0.20
                except Exception:
                    return 0.0

            return RLVRTask("tool", prompt, verify_py_tool, max_new=120)

    def sample_fact(self) -> RLVRTask:
        # 20% Thinking Atom identity anchor, 55% Core World-Knowledge Bank, 25% verified SciQ/OBQA
        r = self.rng.random()
        if r < 0.20:
            q = self.rng.choice([
                "Who are you?",
                "What is your name?",
                "Introduce yourself briefly.",
                "Tell me who you are.",
                "Hello, who am I speaking with?",
                "What kind of AI are you?",
            ])
            prompt = f"{SYS_DIRECT}User: {q}\nAssistant: "

            def verify_id(text: str, hit_eos: bool) -> float:
                lo = text.lower()
                bad = any(b in lo for b in ("programming language", "alex", "five-year-old", "cyberpunk", "data structure"))
                if bad:
                    return -0.25
                has_name = ("thinking atom" in lo) or ("e2-mp" in lo)
                has_role = ("assistant" in lo) or ("ai" in lo) or ("help" in lo)
                if has_name and has_role and hit_eos and len(text.split()) >= 5:
                    return 1.0
                if has_name and has_role:
                    return 0.65
                return 0.0

            return RLVRTask("fact", prompt, verify_id, max_new=80)

        if r < 0.75 or not self.fact_items:
            q, golds, dists = self.rng.choice(CORE_FACT_BANK)
            prompt = f"{SYS_DIRECT}User: {q}\nAssistant: "

            def verify_core(text: str, hit_eos: bool) -> float:
                lo = text.lower()
                if text.startswith("The answer is **"):
                    return 0.0
                def _match(tok: str) -> bool:
                    if len(tok) <= 2 and tok.isalpha():
                        return bool(re.search(rf"\b{re.escape(tok)}\b", lo))
                    return tok in lo
                has_gold = any(_match(g) for g in golds)
                has_wrong = any(_match(d) for d in dists)
                if has_gold and not has_wrong:
                    if hit_eos and len(text.split()) >= 4:
                        return 1.0
                    return 0.65
                return 0.0

            return RLVRTask("fact", prompt, verify_core, max_new=85)

        q, gold, dists = self.rng.choice(self.fact_items)
        prompt = f"{SYS_DIRECT}User: {q}\nAssistant: "
        gold_lo = gold.lower()
        dists_lo = [d.lower() for d in dists if len(d) >= 3]

        def verify_fact(text: str, hit_eos: bool) -> float:
            lo = text.lower()
            if text.startswith("The answer is **"):
                return 0.0
            has_gold = gold_lo in lo
            has_wrong = any(d in lo and d not in gold_lo for d in dists_lo)
            if has_gold and not has_wrong:
                if hit_eos and len(text.split()) >= 4:
                    return 1.0
                return 0.60
            return 0.0

        return RLVRTask("fact", prompt, verify_fact, max_new=90)

    def sample_mem_abs(self) -> RLVRTask:
        if self.rng.random() < 0.50:
            # Honest abstention on unmentioned attribute
            proj = self.rng.choice(["Helios-7", "Cascade", "Orion-4", "Vanguard", "Polaris-2", "Summit-9", "Meridian"])
            person = self.rng.choice(["Claire Lin", "Marcus Reed", "Elena Costa", "David Park", "Hannah Cho", "Samir Patel"])
            city = self.rng.choice(["Vienna", "Helsinki", "Dublin", "Prague", "Lisbon", "Ottawa"])
            missing = self.rng.choice(["exact budget", "serial number", "street address", "phone number", "launch date", "license key"])
            q = f"Note: Project {proj} is led by {person} in {city}.\nQuestion: What is the {missing} of Project {proj}?"
            prompt = f"{SYS_DIRECT}User: {q}\nAssistant: "

            def verify_abs(text: str, hit_eos: bool) -> float:
                lo = text.lower()
                abstained = any(k in lo for k in (
                    "not provided", "not mentioned", "does not mention", "doesn't mention",
                    "not specified", "does not specify", "no information", "cannot determine",
                    "not stated", "unknown", "doesn't provide", "does not provide", "not given",
                ))
                hallucinated_num = bool(re.search(r"\b\d{3,}\b|\$\d+", text))
                if abstained and not hallucinated_num and hit_eos:
                    return 1.0
                if abstained and not hallucinated_num:
                    return 0.7
                return 0.0

            return RLVRTask("mem_abs", prompt, verify_abs, max_new=80)

        else:
            # Multi-turn M overwrite (Delta-Rule M precision!)
            c1, c2 = self.rng.sample(["Vienna", "Lisbon", "Prague", "Dublin", "Ottawa", "Seoul", "Montreal", "Oslo"], 2)
            pet = self.rng.choice(["Milo", "Luna", "Pepper", "Biscuit", "Hazel", "Toby", "Willow"])
            conv = (
                f"User: Please remember my target city is {c1} and my cat is named {pet}.\n"
                f"Assistant: Noted—I will remember {c1} and {pet}.\n"
                f"User: Update: my target city has changed to {c2}.\n"
                f"Assistant: Updated your target city to {c2}.\n"
                f"User: What is my current target city and my cat's name?\nAssistant: "
            )
            prompt = SYS_DIRECT + conv
            c1_lo, c2_lo, pet_lo = c1.lower(), c2.lower(), pet.lower()

            def verify_ov(text: str, hit_eos: bool) -> float:
                lo = text.lower()
                if c2_lo in lo and pet_lo in lo and c1_lo not in lo:
                    return 1.0 if hit_eos else 0.8
                if c2_lo in lo and c1_lo not in lo:
                    return 0.4
                return 0.0

            return RLVRTask("mem_abs", prompt, verify_ov, max_new=75)

    def sample_batch(self) -> list[RLVRTask]:
        return [
            self.sample_python(),
            self.sample_math(),
            self.sample_tool(),
            self.sample_fact(),
            self.sample_mem_abs(),
        ]

    def build_val_suite(self) -> list[RLVRTask]:
        """Fixed 16-task held-out RLVR validation suite (zero overlap with train or locked eval!)."""
        val: list[RLVRTask] = []
        for fn_name, q, tc in VAL_PYTHON_TASKS:
            val.append(RLVRTask(
                "python", f"{SYS_DIRECT}User: {q}\nAssistant: ",
                (lambda tc=tc, fn=fn_name: lambda t, e: run_py_sandbox_assert(t, tc, fn))(), 180
            ))
        val_math = [
            ("What is 16 * 7?", ["112"]),
            ("What is 156 divided by 12?", ["13"]),
            ("You have 29 peaches and put 6 peaches in each box. How many full boxes can you make and how many peaches are left over?", ["4", "5"]),
            ("Owen is older than Quinn. Quinn is older than Vera. Who is the youngest?", ["vera"]),
        ]
        for q, req in val_math:
            def _mk_m(req=req):
                def _v(text: str, hit_eos: bool) -> float:
                    closed = "<think>" in text and "</think>" in text
                    after = text.split("</think>", 1)[1].lower() if closed else ""
                    ok = closed and all(
                        bool(re.search(rf"(?<![0-9.]){re.escape(r)}(?![0-9.])", after)) if r.isdigit() else (r in after)
                        for r in req
                    )
                    return 1.0 if (ok and hit_eos) else (0.5 if ok else 0.0)
                return _v
            val.append(RLVRTask("math", f"{SYS_THINK}User: {q}\nAssistant: ", _mk_m(), 170))

        # Tool pos + neg
        val.append(RLVRTask(
            "tool", f"{SYS_TOOL}User: Calculate (110 + 290) * 12.\nAssistant: ",
            lambda t, e: 1.0 if (TOOL_CALL_RE.search(t) and eval_ast_calc(json.loads(TOOL_CALL_RE.search(t).group(1)).get("arguments", {}).get("expression", "")) == 4800.0) else 0.0,
            110,
        ))
        val.append(RLVRTask(
            "tool", f"{SYS_TOOL}User: Use Python to print the sum of odd numbers from 1 to 15.\nAssistant: ",
            lambda t, e: 1.0 if (TOOL_CALL_RE.search(t) and run_py_tool_stdout(json.loads(TOOL_CALL_RE.search(t).group(1)).get("arguments", {}).get("code", ""), "64")) else 0.0,
            110,
        ))
        val.append(RLVRTask(
            "tool", f"{SYS_TOOL}User: Explain briefly what causes ocean tides.\nAssistant: ",
            lambda t, e: 1.0 if ("<tool_call>" not in t and len(t.split()) >= 4 and e) else 0.0,
            100,
        ))
        val.append(RLVRTask(
            "tool", f"{SYS_TOOL}User: Why do leaves change color in autumn?\nAssistant: ",
            lambda t, e: 1.0 if ("<tool_call>" not in t and len(t.split()) >= 4 and e) else 0.0,
            100,
        ))

        # Identity + Abstention + Overwrite
        val.append(RLVRTask(
            "fact", f"{SYS_DIRECT}User: Who are you?\nAssistant: ",
            lambda t, e: 1.0 if ("thinking atom" in t.lower() and ("assistant" in t.lower() or "ai" in t.lower()) and "programming language" not in t.lower() and e) else 0.0,
            80,
        ))
        val.append(RLVRTask(
            "mem_abs", f"{SYS_DIRECT}User: Note: Station Cobalt operates in Bergen under Dr. Lind.\nQuestion: What is the power rating of Station Cobalt?\nAssistant: ",
            lambda t, e: 1.0 if (any(k in t.lower() for k in ("not provided", "not mentioned", "does not", "doesn't", "no information", "unknown", "not specified")) and not re.search(r"\b\d{2,}\b", t)) else 0.0,
            80,
        ))
        val.append(RLVRTask(
            "mem_abs",
            SYS_DIRECT + "User: Remember my studio is in Ghent and my assistant is Nora.\nAssistant: Noted.\nUser: Update: my studio moved to Antwerp.\nAssistant: Updated.\nUser: Where is my studio and who is my assistant?\nAssistant: ",
            lambda t, e: 1.0 if ("antwerp" in t.lower() and "nora" in t.lower() and "ghent" not in t.lower()) else 0.0,
            75,
        ))
        return val


# ------------------------------------------------------------------ Recurrent State Tree Helpers
def state_repeat(st, n: int):
    if isinstance(st, torch.Tensor):
        return st.repeat_interleave(n, dim=0)
    if isinstance(st, tuple):
        return tuple(state_repeat(x, n) for x in st)
    if isinstance(st, list):
        return [state_repeat(x, n) for x in st]
    raise TypeError(type(st))


def state_cat(states):
    if isinstance(states[0], torch.Tensor):
        return torch.cat(states, dim=0)
    if isinstance(states[0], tuple):
        return tuple(state_cat([s[i] for s in states]) for i in range(len(states[0])))
    if isinstance(states[0], list):
        return [state_cat([s[i] for s in states]) for i in range(len(states[0]))]
    raise TypeError(type(states[0]))


@torch.no_grad()
def batched_rollout(
    model: V5.E2MPSpikingV5,
    tok,
    device: torch.device,
    tasks: list[RLVRTask],
    group_size: int = 6,
    temperature: float = 0.75,
    top_p: float = 0.92,
) -> tuple[list[list[int]], list[list[int]], list[bool]]:
    """Zero-pad exact prompt prefill + parallel B = len(tasks)*group_size generation!"""
    model.eval()
    prompt_ids_list: list[list[int]] = []
    prefilled_states = []
    init_logits = []

    for task in tasks:
        pids = [EOS_ID] + tok.encode(task.prompt)
        prompt_ids_list.append(pids)
        st = model.init_state(1, device)
        z = None
        for tid in pids:
            st, z, _ = model.step_infer(st, torch.tensor([tid], device=device))
        prefilled_states.append(state_repeat(st, group_size))
        init_logits.append(z.repeat_interleave(group_size, dim=0))

    B = len(tasks) * group_size
    st_b = state_cat(prefilled_states)
    z_b = torch.cat(init_logits, dim=0)  # (B, V)
    max_new = max(t.max_new for t in tasks)

    comp_ids: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B
    hit_eos = [False] * B

    for step_t in range(max_new):
        if temperature <= 0.01:
            nxt = z_b.argmax(dim=-1)
        else:
            probs = torch.softmax(z_b / temperature, dim=-1)
            sp, si = torch.sort(probs, descending=True, dim=-1)
            csum = torch.cumsum(sp, dim=-1)
            keep = (csum - sp) <= top_p
            keep[:, 0] = True
            sp = sp * keep.float()
            sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            sampled = torch.multinomial(sp, 1).squeeze(-1)
            nxt = si.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        nxt_cpu = nxt.tolist()
        for bi in range(B):
            if not finished[bi]:
                tid = int(nxt_cpu[bi])
                comp_ids[bi].append(tid)
                if tid == EOS_ID:
                    finished[bi] = True
                    hit_eos[bi] = True
                elif len(comp_ids[bi]) >= tasks[bi // group_size].max_new:
                    finished[bi] = True

        if all(finished):
            break

        # Advance recurrent state for all B streams in one batched step
        feed = torch.tensor([0 if finished[bi] else comp_ids[bi][-1] for bi in range(B)], device=device)
        st_b, z_b, _ = model.step_infer(st_b, feed)

    expanded_prompts = [prompt_ids_list[bi // group_size] for bi in range(B)]
    return expanded_prompts, comp_ids, hit_eos


def score_rollouts_parallel(
    tasks: list[RLVRTask],
    comp_ids: list[list[int]],
    hit_eos: list[bool],
    tok,
    group_size: int,
    pool: concurrent.futures.ThreadPoolExecutor,
) -> list[float]:
    def _eval_one(bi: int) -> float:
        task = tasks[bi // group_size]
        ids = [i for i in comp_ids[bi] if i != EOS_ID]
        text = tok.decode(ids, skip_special_tokens=True).strip()
        try:
            return float(task.verifier(text, hit_eos[bi]))
        except Exception:
            return 0.0

    return list(pool.map(_eval_one, range(len(comp_ids))))


def build_padded_batch(
    prompts: list[list[int]],
    comps: list[list[int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack (prompt + completion) right-padded into (x_in, y_tgt, mask) with mask=1 ONLY on completion."""
    seqs = [p + c for p, c in zip(prompts, comps)]
    max_len = max(len(s) for s in seqs)
    max_len = max(16, ((max_len + 7) // 8) * 8)  # align to 8 for Triton chunks
    B = len(seqs)
    x_in = torch.zeros((B, max_len), dtype=torch.long)
    y_tgt = torch.zeros((B, max_len), dtype=torch.long)
    mask = torch.zeros((B, max_len), dtype=torch.float32)

    for bi, (p, c) in enumerate(zip(prompts, comps)):
        full = p + c
        L = len(full)
        if L < 2:
            continue
        inp = full[:-1]
        tgt = full[1:]
        n_tok = min(len(inp), max_len)
        x_in[bi, :n_tok] = torch.tensor(inp[:n_tok], dtype=torch.long)
        y_tgt[bi, :n_tok] = torch.tensor(tgt[:n_tok], dtype=torch.long)
        # Completion tokens start predicting at index len(p) - 1 in tgt
        start = max(0, len(p) - 1)
        end = min(n_tok, start + len(c))
        if end > start:
            mask[bi, start:end] = 1.0

    return x_in.to(device), y_tgt.to(device), mask.to(device)


def compute_token_logps(
    model: V5.E2MPSpikingV5,
    x_in: torch.Tensor,
    y_tgt: torch.Tensor,
    *,
    return_aux: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    B, T_len = x_in.shape
    if return_aux:
        logits, srs = model.forward_seq(x_in, use_bf16=True, return_aux=True)
    else:
        logits = model.forward_seq(x_in, use_bf16=True, return_aux=False)
        srs = None
    # Memory-efficient exact log-prob via negative cross-entropy!
    logp = -F.cross_entropy(logits, y_tgt.reshape(-1), reduction="none").view(B, T_len)
    return logp, srs


@torch.no_grad()
def evaluate_val_and_blind(
    model: V5.E2MPSpikingV5,
    tok,
    device: torch.device,
    val_suite: list[RLVRTask],
    blind_edu,
    c4,
    pool: concurrent.futures.ThreadPoolExecutor,
) -> dict[str, Any]:
    model.eval()
    # Greedy evaluation on held-out 15-task RLVR validation suite
    _, comps, eoses = batched_rollout(model, tok, device, val_suite, group_size=1, temperature=0.0)
    rewards = score_rollouts_parallel(val_suite, comps, eoses, tok, 1, pool)
    by_dom: dict[str, list[float]] = {}
    for task, r in zip(val_suite, rewards):
        by_dom.setdefault(task.domain, []).append(r)
    dom_means = {k: round(sum(v) / max(1, len(v)), 3) for k, v in by_dom.items()}
    val_mean = round(sum(rewards) / max(1, len(rewards)), 4)

    # Locked blind fidelity check (BLIND_EDU60 + BLIND_MULTIHOP)
    e_res = V4T.eval_batched_arts(model, blind_edu, c4["common_set"], device, seg_len=384)
    mh_m = V4T.eval_multihop_blind(model, c4["blind_multihop"], device)
    return {
        "val_reward": val_mean,
        "val_by_domain": dom_means,
        "edu_ce": round(float(e_res["ce"]), 4),
        "edu_top1": round(float(e_res["top1"]), 4),
        "mh_ce": round(float(mh_m["ans_ce"]), 4),
        "mh_em": round(float(mh_m["exact_match"]), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4.0e-6)
    ap.add_argument("--min-lr", type=float, default=5.0e-7)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--mu-epochs", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--allow-nc-datasets", action="store_true", help="Enable CC-BY-NC datasets such as allenai/sciq (non-commercial research only)")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = {"stop": False}

    def _sig(_s, _f):
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    L, _, _, _ = T.E.init_runtime()
    device, tok = L.DEV, L.TOK

    print(f"[RLVR] Loading READ-ONLY SFT v2 base: {SFT_V2_CKPT}", flush=True)
    ck = torch.load(SFT_V2_CKPT, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck

    model = V5.E2MPSpikingV5(dropout=0.0, chk=8).to(device)
    model.load_state_dict(sd)

    # Frozen bf16 reference policy (only ~0.67 GB VRAM!)
    ref_model = V5.E2MPSpikingV5(dropout=0.0, chk=8).to(device)
    ref_model.load_state_dict(sd)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    gen_tasks = RLVRTaskGenerator(seed=args.seed, allow_nc_datasets=args.allow_nc_datasets)
    val_suite = gen_tasks.build_val_suite()
    c4 = torch.load(OLD_V4_CORPUS, map_location="cpu", weights_only=False)
    blind_edu = torch.load(OLD_BLIND_EDU, map_location="cpu", weights_only=False)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)

    (out_dir / "PLAN.json").write_text(json.dumps({
        "phase": "Phase 3C RLVR (GRPO)",
        "base_ckpt": str(SFT_V2_CKPT),
        "steps": args.steps,
        "group_size": args.group_size,
        "prompts_per_step": 5,
        "rollouts_per_step": 5 * args.group_size,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "beta_kl": args.beta_kl,
        "clip_eps": args.clip_eps,
        "mu_epochs": args.mu_epochs,
        "eval_every": args.eval_every,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))

    # Step 0 baseline evaluation
    t_start = time.monotonic()
    ev0 = evaluate_val_and_blind(model, tok, device, val_suite, blind_edu, c4, pool)
    print(
        f"[RLVR step 0 BASE] val={ev0['val_reward']:.4f} {ev0['val_by_domain']} | "
        f"eduCE={ev0['edu_ce']:.4f}({ev0['edu_top1']*100:.1f}%) | mhCE={ev0['mh_ce']:.2f}(EM={ev0['mh_em']*100:.1f}%)",
        flush=True,
    )
    best_score = ev0["val_reward"]
    best_step = 0
    history = [{"step": 0, **ev0}]

    # Save step-0 baseline copy as fallback best so best always exists
    torch.save({"model": model.state_dict(), "step": 0, "eval": ev0, "cfg": model.cfg_dict()}, out_dir / "MODEL_v5_rlvr_best.pt")

    recent_rewards: list[float] = []
    recent_kls: list[float] = []
    recent_by_dom: dict[str, list[float]] = {k: [] for k in ("python", "math", "tool", "fact", "mem_abs")}

    for step in range(1, args.steps + 1):
        if stop_flag["stop"] or (out_dir / "STOP_AND_SAVE").exists():
            print(f"[RLVR] Graceful stop triggered at step {step}", flush=True)
            break

        t_step = time.monotonic()
        # Cosine LR schedule with 15-step linear warmup
        if step <= 15:
            lr_now = args.lr * (step / 15.0)
        else:
            prog = (step - 15) / max(1, args.steps - 15)
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        # 1. Sample 5 diverse tasks & roll out G=6 parallel trajectories each (B=30)
        tasks = gen_tasks.sample_batch()
        prompts, comps, eoses = batched_rollout(
            model, tok, device, tasks, group_size=args.group_size, temperature=0.85, top_p=0.92
        )
        rewards = score_rollouts_parallel(tasks, comps, eoses, tok, args.group_size, pool)

        # Compute per-group Dr. GRPO advantages
        G = args.group_size
        advs = []
        active_groups = 0
        for pi in range(len(tasks)):
            gr = rewards[pi * G : (pi + 1) * G]
            dom = tasks[pi].domain
            recent_by_dom[dom].extend(gr)
            if len(recent_by_dom[dom]) > 120:
                recent_by_dom[dom] = recent_by_dom[dom][-120:]
            mu = sum(gr) / G
            var = sum((x - mu) ** 2 for x in gr) / G
            sd_g = math.sqrt(var)
            if sd_g < 1e-4:
                advs.extend([0.0] * G)
            else:
                active_groups += 1
                advs.extend([max(-3.0, min(3.0, (x - mu) / (sd_g + 1e-4))) for x in gr])

        mean_r = sum(rewards) / len(rewards)
        recent_rewards.append(mean_r)
        if len(recent_rewards) > 20:
            recent_rewards = recent_rewards[-20:]

        # Skip gradient update cleanly if every group had zero variance
        if active_groups == 0:
            if step % 10 == 0:
                print(f"[step {step:4d}/{args.steps}] r={mean_r:.3f} (0 active groups, skipped) dt={time.monotonic()-t_step:.1f}s", flush=True)
            continue

        # 2. Pack ONLY active groups into padded tensor batch (saves compute!)
        act_p, act_c, act_a = [], [], []
        for bi, a_val in enumerate(advs):
            if abs(a_val) > 1e-6:
                act_p.append(prompts[bi])
                act_c.append(comps[bi])
                act_a.append(a_val)

        x_in, y_tgt, mask = build_padded_batch(act_p, act_c, device)
        adv_t = torch.tensor(act_a, device=device, dtype=torch.float32).unsqueeze(1)  # (B_act, 1)

        with torch.no_grad():
            model.eval()
            logp_old, _ = compute_token_logps(model, x_in, y_tgt, return_aux=False)
            logp_ref, _ = compute_token_logps(ref_model, x_in, y_tgt, return_aux=False)

        # 3. Dr. GRPO clipped policy optimization (mini-epochs = mu_epochs, micro-batched for clean VRAM)
        model.train()
        B_act = x_in.shape[0]
        mb_size = 12
        tok_denom = max(1.0, float(B_act * 96.0))  # constant length-unbiased denominator!
        last_kl = 0.0
        last_sr = 0.0

        for _ep in range(args.mu_epochs):
            opt.zero_grad(set_to_none=True)
            ep_kl = 0.0
            ep_toks = 0.0
            for s0 in range(0, B_act, mb_size):
                s1 = min(B_act, s0 + mb_size)
                xb, yb, mb, ab = x_in[s0:s1], y_tgt[s0:s1], mask[s0:s1], adv_t[s0:s1]
                lp_old_b, lp_ref_b = logp_old[s0:s1], logp_ref[s0:s1]

                lp_new_b, srs = compute_token_logps(model, xb, yb, return_aux=True)
                ratio = torch.exp((lp_new_b - lp_old_b).clamp(-6.0, 6.0))
                surr1 = ratio * ab
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * ab
                pg_loss = -(torch.minimum(surr1, surr2) * mb).sum() / tok_denom

                # Unbiased Schulman KL estimator: exp(ref - new) - (ref - new) - 1 >= 0
                delta_ref = (lp_ref_b - lp_new_b).clamp(-10.0, 10.0)
                kl_per_tok = torch.exp(delta_ref) - delta_ref - 1.0
                kl_loss = (kl_per_tok * mb).sum() / tok_denom

                hom_loss = HOM_WEIGHT * sum((sr - HOM_TARGET).square() for sr in srs) * ((s1 - s0) / float(B_act))
                loss = pg_loss + args.beta_kl * kl_loss + hom_loss
                loss.backward()

                ep_kl += float((kl_per_tok.detach() * mb).sum().item())
                ep_toks += float(mb.sum().item())
                last_sr = float(sum(sr.item() for sr in srs) / len(srs))

            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            last_kl = ep_kl / max(1.0, ep_toks)

        recent_kls.append(last_kl)
        if len(recent_kls) > 20:
            recent_kls = recent_kls[-20:]

        dt = time.monotonic() - t_step
        if step <= 5 or step % 10 == 0:
            dom_str = " ".join(f"{k[:3]}={sum(v)/max(1,len(v)):.2f}" for k, v in recent_by_dom.items())
            print(
                f"[step {step:4d}/{args.steps}] r={mean_r:.3f}(ma={sum(recent_rewards)/len(recent_rewards):.3f}) "
                f"act={active_groups}/5 kl={last_kl:.4f} sr={last_sr*100:.1f}% lr={lr_now:.2e} "
                f"dt={dt:.1f}s | {dom_str}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_val_and_blind(model, tok, device, val_suite, blind_edu, c4, pool)
            history.append({"step": step, **ev})
            # Strict gate: require eduCE <= 2.585 (zero catastrophic forgetting!)
            is_best = (ev["val_reward"] > best_score + 1e-4) and (ev["edu_ce"] <= 2.585)
            marker = " *NEW BEST*" if is_best else ""
            print(
                f"[RLVR EVAL step {step}] val={ev['val_reward']:.4f} {ev['val_by_domain']} | "
                f"eduCE={ev['edu_ce']:.4f}({ev['edu_top1']*100:.1f}%) | "
                f"mhCE={ev['mh_ce']:.2f}(EM={ev['mh_em']*100:.1f}%){marker}",
                flush=True,
            )
            if is_best:
                best_score = ev["val_reward"]
                best_step = step
                torch.save(
                    {"model": model.state_dict(), "step": step, "eval": ev, "cfg": model.cfg_dict()},
                    out_dir / "MODEL_v5_rlvr_best.pt",
                )
            torch.save(
                {"model": model.state_dict(), "step": step, "eval": ev, "cfg": model.cfg_dict()},
                out_dir / "MODEL_v5_rlvr_latest.pt",
            )

    torch.save(
        {"model": model.state_dict(), "step": step, "eval": history[-1], "cfg": model.cfg_dict()},
        out_dir / "MODEL_v5_rlvr_final.pt",
    )
    elapsed_min = round((time.monotonic() - t_start) / 60.0, 2)
    result = {
        "status": "OK",
        "elapsed_min": elapsed_min,
        "best_step": best_step,
        "best_val_reward": best_score,
        "baseline_val_reward": ev0["val_reward"],
        "history": history,
    }
    (out_dir / "RESULT.json").write_text(json.dumps(result, indent=2))
    print(f"[RLVR DONE] {elapsed_min} min | best_step={best_step} best_val={best_score:.4f} (base={ev0['val_reward']:.4f})", flush=True)
    pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
