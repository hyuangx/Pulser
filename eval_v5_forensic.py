#!/usr/bin/env python3
"""E2-MP Spiking v5 — Deep Forensic Diagnostic (Base 14.55B vs SFT 1.5k).

Designed to brutally expose EVERY real failure mode as direct engineering input
for the next improvement cycle (SFT v2 / data / decoding / architecture).
"""

import json
import re
import subprocess
import sys
import tempfile
import os
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_e2mp_clean1m as T
import e2mp_v5_model as V5

ROOT = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent))
BASE_CKPT = ROOT / "runs/e2mp_v5_spiking_335m_optC_14p5b_20261219/MODEL_v5_optC_best_edu.pt"
SFT_CKPT = ROOT / "runs/e2mp_v5_spiking_335m_sft_v2_20261223/MODEL_v5_sft_v2_best.pt"

SYS_DIRECT = "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. Answer clearly and accurately.\n"
SYS_THINK = "System: You are E2-MP v5, a scholarly assistant. Think step by step concisely inside <think>...</think>, then give a clear final answer.\n"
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


@torch.no_grad()
def gen(model, tok, device, prompt: str, max_new: int = 160, rep_pen: float = 1.0) -> tuple[str, bool, int]:
    ids = [0] + tok.encode(prompt)
    st = model.init_state(1, device)
    z = None
    for tid in ids:
        st, z, _ = model.step_infer(st, torch.tensor([tid], device=device))
    out = []
    rec = list(ids[-64:])
    hit_eos = False
    for _ in range(max_new):
        lg = z[0].clone()
        if rep_pen > 1.0:
            for tid in set(rec[-48:]):
                lg[tid] = lg[tid] / rep_pen if lg[tid] > 0 else lg[tid] * rep_pen
        nxt = int(lg.argmax(-1).item())
        if nxt == 0:
            hit_eos = True
            break
        out.append(nxt)
        rec.append(nxt)
        st, z, _ = model.step_infer(st, torch.tensor([nxt], device=device))
    return tok.decode(out, skip_special_tokens=True).strip(), hit_eos, len(out)


def run_py(txt: str, test_code: str) -> tuple[bool, str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, re.DOTALL | re.IGNORECASE)
    code = blocks[0] if blocks else txt
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n\n" + test_code + "\nprint('OK')\n")
        p = tf.name
    try:
        r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=4)
        return (r.returncode == 0 and "OK" in r.stdout), (r.stdout + r.stderr).strip().replace("\n", " | ")[:140]
    except Exception as e:
        return False, str(e)
    finally:
        os.unlink(p)


def load_model(ckpt_path: Path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = V5.E2MPSpikingV5(dropout=0.0, chk=8).to(device)
    m.load_state_dict(ck["model"] if "model" in ck else ck)
    m.eval()
    return m


def main():
    t0 = time.monotonic()
    L, _, _, _ = T.E.init_runtime()
    dev, tok = L.DEV, L.TOK

    # --- PART A: Check Base 14.55B raw knowledge on the exact questions SFT missed! ---
    print("============================================================")
    print("AXIS 1: BASE 14.55B vs SFT 1.5k — KNOWLEDGE RETENTION & DRIFT")
    print("============================================================")
    base_m = load_model(BASE_CKPT, dev)
    base_checks = [
        ("Largest planet", "The largest planet in the Solar System is", "Which planet is the largest in the Solar System?"),
        ("Sky blue", "The sky appears blue primarily because of", "Explain briefly why the sky appears blue."),
        ("Stack vs Queue", "In computer science, a stack follows LIFO whereas a queue follows", "Explain the key difference between a stack and a queue."),
        ("Iron Latin", "The chemical symbol for iron is Fe, derived from the Latin word", "What is the chemical symbol for iron and its Latin origin?"),
        ("Versailles", "The Treaty of Versailles was signed in the year", "In what year was the Treaty of Versailles signed?"),
        ("Relativity", "Albert Einstein published the theory of general relativity in the year", "In what year did Albert Einstein publish general relativity?"),
        ("Water formula", "The chemical formula for water is", "What is the chemical formula for water?"),
        ("Photosynthesis", "During photosynthesis, plants convert sunlight, water, and", "What inputs do plants use in photosynthesis?"),
    ]
    base_out = {}
    for label, comp_p, _ in base_checks:
        txt, _, _ = gen(base_m, tok, dev, comp_p, max_new=35, rep_pen=1.0)
        base_out[label] = txt.replace("\n", " ")[:95]
    del base_m
    torch.cuda.empty_cache()

    sft_m = load_model(SFT_CKPT, dev)
    for label, _, chat_q in base_checks:
        stxt, seos, _ = gen(sft_m, tok, dev, f"{SYS_DIRECT}User: {chat_q}\nAssistant: ", max_new=85, rep_pen=1.05)
        print(f"  [{label:14s}]")
        print(f"    BASE: {base_out[label]}")
        print(f"    SFT : {stxt.replace(chr(10),' ')[:130]} (eos={seos})")

    # --- PART B: Real-User Everyday Instruction Following & Open Chat ---
    print("\n============================================================")
    print("AXIS 2: DAILY CHAT, IDENTITY, INSTRUCTION FOLLOWING (8 PROMPTS)")
    print("============================================================")
    daily = [
        ("Identity", "Hi! Who are you and what can you help me with?"),
        ("List-3", "Give me 3 practical tips for sleeping better. Use a numbered list."),
        ("Summarize", "Summarize this in one sentence: Solar panels convert sunlight into electricity using photovoltaic cells. Over the past decade, manufacturing costs have fallen sharply, making solar one of the cheapest energy sources worldwide."),
        ("Format-JSON", "Return a JSON object with keys 'city' and 'country' for Tokyo."),
        ("Email", "Write a polite 2-sentence email declining a Friday afternoon meeting."),
        ("Compare", "Compare cats and dogs in 2 short bullet points."),
        ("Logic-trap", "If all roses are flowers and some flowers fade quickly, does it follow that all roses fade quickly?"),
        ("Translate", "Translate 'Good morning, how are you?' into French."),
    ]
    for label, q in daily:
        txt, eos, n = gen(sft_m, tok, dev, f"{SYS_DIRECT}User: {q}\nAssistant: ", max_new=120, rep_pen=1.05)
        print(f"  [{label:11s}] ({n}t, eos={eos}) -> {txt.replace(chr(10),' \\n ')[:190]}")

    # --- PART C: Multi-Step <think> CoT Stress Test ---
    print("\n============================================================")
    print("AXIS 3: MULTI-STEP <think> REASONING STRESS TEST (6 PROMPTS)")
    print("============================================================")
    cots = [
        ("2step-addsub", "A library had 80 books. It lent out 27 books and bought 19 new books. How many books does it have now?", "72"),
        ("percent", "What is 15% of 200?", "30"),
        ("multi-item", "Alice buys 3 notebooks at $4 each and 2 pens at $1.50 each. What is the total cost?", "15"),
        ("age-word", "Tom is 12 years old. His sister is twice as old as Tom. How old will his sister be in 5 years?", "29"),
        ("logic-ord", "Anna is taller than Ben. Ben is taller than Clara. Who is the shortest?", "clara"),
        ("div-rem", "You have 25 cookies and put 4 cookies in each box. How many full boxes can you make and how many cookies are left over?", "6"),
    ]
    for label, q, gold in cots:
        txt, eos, n = gen(sft_m, tok, dev, f"{SYS_THINK}User: {q}\nAssistant: ", max_new=170, rep_pen=1.05)
        closed = ("<think>" in txt and "</think>" in txt)
        hit = gold in txt.lower()
        print(f"  [{label:12s}] hit={hit} closed={closed} eos={eos} ({n}t) -> {txt.replace(chr(10),' \\n ')[:210]}")

    # --- PART D: Out-of-Template Tool Generalization ---
    print("\n============================================================")
    print("AXIS 4: OUT-OF-TEMPLATE TOOL CALLING GENERALIZATION (5 PROMPTS)")
    print("============================================================")
    tools_t = [
        ("calc-paren", "Calculate (125 + 375) * 14."),
        ("calc-sqrt", "What is the square root of 2025?"),
        ("py-evens", "Use Python to print the sum of even numbers from 2 to 20."),
        ("py-sort", "Use Python to sort the list [9, 3, 7, 1, 5] and print it."),
        ("py-len", "Use Python to print the length of the string 'spiking_neuron'."),
    ]
    for label, q in tools_t:
        txt, eos, n = gen(sft_m, tok, dev, f"{SYS_TOOL}User: {q}\nAssistant: ", max_new=110, rep_pen=1.05)
        print(f"  [{label:11s}] ({n}t) -> {txt.replace(chr(10),' \\n ')[:190]}")

    # --- PART E: Deep Multi-Turn M Retention + Filler + Overwrite ---
    print("\n============================================================")
    print("AXIS 5: MULTI-TURN M RETENTION WITH FILLER & DUAL-FACT OVERWRITE")
    print("============================================================")
    # Test streaming state directly
    turns_seq = [
        "Please remember two facts: my project code is DELTA-9 and my mentor is Dr. Sato.",
        "By the way, what is the boiling point of water in Celsius?",
        "Update: my project code has changed from DELTA-9 to OMEGA-4.",
        "What is my current project code?",
        "And who is my mentor?",
    ]
    st = sft_m.init_state(1, dev)
    z = None
    for tid in [0] + tok.encode(SYS_DIRECT):
        st, z, _ = sft_m.step_infer(st, torch.tensor([tid], device=dev))
    rec = []
    for ti, u in enumerate(turns_seq, 1):
        for tid in tok.encode(f"User: {u}\nAssistant: "):
            st, z, _ = sft_m.step_infer(st, torch.tensor([tid], device=dev))
            rec.append(tid)
        out = []
        for _ in range(90):
            lg = z[0].clone()
            for tid in set(rec[-48:]):
                lg[tid] = lg[tid] / 1.05 if lg[tid] > 0 else lg[tid] * 1.05
            nxt = int(lg.argmax(-1).item())
            st, z, _ = sft_m.step_infer(st, torch.tensor([nxt], device=dev))
            rec.append(nxt)
            if nxt == 0:
                break
            out.append(nxt)
        if not out or rec[-1] != 0:
            st, z, _ = sft_m.step_infer(st, torch.tensor([0], device=dev))
            rec.append(0)
        ans = tok.decode(out, skip_special_tokens=True).strip().replace("\n", " ")
        print(f"  Turn {ti} U: {u}")
        print(f"         A: {ans[:170]}")

    # --- PART F: Python Coding Deep Stress Test (rep_pen=1.0 vs 1.07!) ---
    print("\n============================================================")
    print("AXIS 6: PYTHON CODING STRESS TEST (rep_pen=1.0 vs 1.07, 6 TASKS)")
    print("============================================================")
    py_tasks = [
        ("factorial", "Write a Python function factorial(n) that returns n! for non-negative integer n.", "assert factorial(0)==1 and factorial(6)==720"),
        ("max_val", "Write a Python function find_max(nums) that returns the largest number in a non-empty list without using built-in max().", "assert find_max([3,9,2,7])==9 and find_max([-5,-1])==-1"),
        ("dedup", "Write a Python function unique_ordered(items) that removes duplicates while preserving order.", "assert unique_ordered([1,2,1,3,2])==[1,2,3]"),
        ("word_cnt", "Write a Python function word_count(s) that returns a dict mapping each lowercase word to its count.", "assert word_count('Hi hi there')=={'hi':2,'there':1}"),
        ("fizzbuzz", "Write a Python function fizzbuzz(n) returning a list from 1 to n with 'Fizz', 'Buzz', 'FizzBuzz', or str(i).", "assert fizzbuzz(5)==['1','2','Fizz','4','Buzz']"),
        ("flatten", "Write a Python function flatten(nested) that flattens a list of lists into a single list.", "assert flatten([[1,2],[3],[4,5]])==[1,2,3,4,5]"),
    ]
    for rp in (1.0, 1.07):
        passed = 0
        print(f"\n  -- rep_pen={rp} --")
        for name, q, tc in py_tasks:
            txt, eos, _ = gen(sft_m, tok, dev, f"{SYS_DIRECT}User: {q}\nAssistant: ", max_new=180, rep_pen=rp)
            ok, log = run_py(txt, tc)
            passed += int(ok)
            snippet = txt.replace("\n", " \\n ")[:110]
            print(f"    [{'OK' if ok else 'XX'}] {name:10s} | {log[:75] if not ok else 'PASS'} | {snippet}")
        print(f"  => rep_pen={rp} TOTAL: {passed}/{len(py_tasks)}")

    print(f"\n=== FORENSIC DIAGNOSTIC DONE in {time.monotonic()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
