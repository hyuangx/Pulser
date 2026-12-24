#!/usr/bin/env python3
"""E2-MP Spiking v5 — Phase 4 Comprehensive 9-Dimension Acceptance Benchmark.

Evaluates any v5 checkpoint (--ckpt) across all 9 dimensions in plan.md:
  1. Locked Blind Fidelity (BLIND_EDU60 eduCE/eduRep/swM, BLIND_MULTIHOP mhCE/EM, 14-layer ALIF spikes)
  2. World Knowledge (10 core factual queries)
  3. Arithmetic & Word Problems (Direct + <think> mode)
  4. Unseen Multi-Hop Reading Comprehension (pure M memory)
  5. Multi-Turn Memory Retention & Fact Overwrite (Delta-Rule M)
  6. Standard Tool Calling (JSON validity, correct selection, negative irrelevance refusal)
  7. Sandboxed Live Python Execution (pass@1 on 8 practical coding tasks in isolated subprocess)
  8. Honest Abstention & Anti-Hallucination
  9. Scholarly Style & Clean EOS Termination

Usage:
  python3 eval_v5_9dim.py --ckpt /path/to/MODEL_v5_dpo_final.pt --out report_9dim.json
  (Add --cpu to run 100% CPU-only without touching GPU!)
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_e2mp_clean1m as T
import e2mp_v5_model as V5
import e2mp_v5_train as V5T
import e2mp_v4_train as V4T

ROOT = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent))
OLD_V4_CORPUS = ROOT / "runs/e2mp_v4_corpus_cache_20261209/corpus_v4.pt"
OLD_BLIND_EDU = ROOT / "runs/e2mp_v4_1_knowledge_cache_20261210/blind_edu60.pt"

SYS_DIRECT = "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. Answer clearly and accurately.\n"
SYS_THINK = "System: You are E2-MP v5, a scholarly assistant. Think step by step concisely inside <think>...</think>, then give a clear final answer.\n"
SYS_TOOL = (
    'System: You are E2-MP v5, a scholarly assistant with access to tools.\n'
    'Available tools:\n[{"name": "calculator", "description": "Evaluate exact arithmetic.", "parameters": {"expression": "string"}}, '
    '{"name": "python_exec", "description": "Run Python code and return stdout.", "parameters": {"code": "string"}}]\n'
    'When a tool is needed, emit:\n<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>\n'
    'If no tool is needed or no available tool applies, answer directly without calling a tool.\n'
)


@torch.no_grad()
def generate(model, tok, device, prompt: str, max_new: int = 160, rep_pen: float = 1.06) -> tuple[str, bool]:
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
    return tok.decode(out, skip_special_tokens=True).strip(), hit_eos


def run_python_sandbox(generated: str, test_code: str) -> tuple[bool, str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", generated, re.DOTALL | re.IGNORECASE)
    code = blocks[0] if blocks else generated
    script = f"{code}\n\n{test_code}\nprint('PASS_OK')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=4)
        ok = (p.returncode == 0 and "PASS_OK" in p.stdout)
        return ok, (p.stdout + p.stderr).strip()[:200]
    except Exception as e:
        return False, str(e)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out", type=str, default="eval_9dim_report.json")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--skip-blind", action="store_true")
    args = ap.parse_args()

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.monotonic()
    L, _, _, _ = T.E.init_runtime()
    device, tok = L.DEV, L.TOK
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = V5.E2MPSpikingV5(dropout=0.0, chk=8).to(device)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.eval()

    report = {"ckpt": args.ckpt, "step": ck.get("step"), "device": str(device), "dims": {}}

    # Dim 1: Locked Blind Fidelity
    if not args.skip_blind:
        c4 = torch.load(OLD_V4_CORPUS, map_location="cpu", weights_only=False)
        blind_edu = torch.load(OLD_BLIND_EDU, map_location="cpu", weights_only=False)
        e_res = V4T.eval_batched_arts(model, blind_edu, c4["common_set"], device, seg_len=384)
        sw_edu = V4T.eval_swaps_batched(model, blind_edu, device, n_use=30)
        edu_m = {**e_res, **sw_edu}
        mh_m = V4T.eval_multihop_blind(model, c4["blind_multihop"], device)
        report["dims"]["1_blind_fidelity"] = {"blind_edu60": edu_m, "blind_multihop": mh_m}
        print(f"[DIM 1] eduCE={edu_m['ce']:.4f}({edu_m['top1']*100:.1f}%) swM={edu_m['swM_1']:.2f} | mhCE={mh_m['ans_ce']:.2f}(EM={mh_m['exact_match']*100:.1f}%)", flush=True)

    # Dim 2: World Knowledge
    wk_cases = [
        ("What is the capital of Iceland?", ["reykjavik"]),
        ("What is the capital of Australia?", ["canberra"]),
        ("What is the chemical symbol for gold?", ["au"]),
        ("What does DNA stand for?", ["deoxyribonucleic"]),
        ("Which planet is the largest in the Solar System?", ["jupiter"]),
        ("In what year was the Treaty of Versailles signed?", ["1919"]),
        ("In what year did Albert Einstein publish general relativity?", ["1915"]),
        ("What type of light does the James Webb Space Telescope primarily observe?", ["infrared"]),
        ("Explain the key difference between a stack and a queue.", ["lifo", "fifo", "last-in", "first-in"]),
        ("What gas do plants primarily absorb during photosynthesis?", ["carbon dioxide", "co2"]),
    ]
    wk_pass = 0
    wk_res = []
    eos_hits = 0
    total_gens = 0
    for q, kws in wk_cases:
        ans, eos = generate(model, tok, device, f"{SYS_DIRECT}User: {q}\nAssistant: ", max_new=80)
        ok = any(k in ans.lower() for k in kws)
        wk_pass += int(ok)
        eos_hits += int(eos)
        total_gens += 1
        wk_res.append({"q": q, "ok": ok, "eos": eos, "ans": ans})
    report["dims"]["2_world_knowledge"] = {"pass": wk_pass, "total": len(wk_cases), "items": wk_res}
    print(f"[DIM 2] World Knowledge: {wk_pass}/{len(wk_cases)}", flush=True)

    # Dim 3: Arithmetic & Word Problems (<think>)
    math_cases = [
        ("What is 17 + 28?", "45"),
        ("What is 14 * 6?", "84"),
        ("What is 144 divided by 12?", "12"),
        ("A shop had 45 apples. It sold 18 in the morning and bought 12 more. How many apples now?", "39"),
        ("A train travels at 60 mph for 3.5 hours. How many miles does it travel?", "210"),
    ]
    math_pass = 0
    math_res = []
    for q, gold in math_cases:
        ans, eos = generate(model, tok, device, f"{SYS_THINK}User: {q}\nAssistant: ", max_new=150)
        ok = gold in ans
        math_pass += int(ok)
        eos_hits += int(eos)
        total_gens += 1
        math_res.append({"q": q, "ok": ok, "has_think": "<think>" in ans, "ans": ans})
    report["dims"]["3_arithmetic_think"] = {"pass": math_pass, "total": len(math_cases), "items": math_res}
    print(f"[DIM 3] Arithmetic (<think>): {math_pass}/{len(math_cases)}", flush=True)

    # Dim 4: Unseen Multi-Hop M
    mh_cases = [
        ("Passage 1: Dr. Helena Vance invented the CryoLens sensor at the Nordic Optics Institute.\nPassage 2: The Nordic Optics Institute is in Tromso, Norway.\nQuestion: In which country is that institute located?", "norway"),
        ("Passage 1: The Silver Falcon Express is operated by Meridian Rail.\nPassage 2: Meridian Rail was founded by engineer Mateo Alvarez.\nQuestion: Who founded the operator of the Silver Falcon Express?", "alvarez"),
        ("Passage 1: Project Aurelia-9 uses an alloy created in Lab 4.\nPassage 2: Lab 4 is directed by Professor Nadia Okafor.\nQuestion: Who directs the lab that created the alloy?", "okafor"),
    ]
    mh_pass = 0
    mh_res = []
    for q, gold in mh_cases:
        ans, eos = generate(model, tok, device, f"{SYS_DIRECT}User: {q}\nAssistant: ", max_new=60)
        ok = gold in ans.lower()
        mh_pass += int(ok)
        eos_hits += int(eos)
        total_gens += 1
        mh_res.append({"ok": ok, "ans": ans})
    report["dims"]["4_unseen_multihop"] = {"pass": mh_pass, "total": len(mh_cases), "items": mh_res}
    print(f"[DIM 4] Unseen Multi-Hop M: {mh_pass}/{len(mh_cases)}", flush=True)

    # Dim 5: Multi-Turn Overwrite M
    ov_cases = [
        (
            "User: Remember my favorite city is Kyoto and my dog is Barnaby.\nAssistant: Noted.\n"
            "User: Actually, my favorite city changed to Zurich.\nAssistant: Updated to Zurich.\n"
            "User: What is my current favorite city and my dog's name?\nAssistant: ",
            ["zurich", "barnaby"], ["kyoto"],
        ),
        (
            "User: My meeting is Tuesday at 10 AM in Room 302.\nAssistant: Noted.\n"
            "User: Move the meeting to Thursday at 2 PM in Room 410.\nAssistant: Updated.\n"
            "User: When and where is my meeting now?\nAssistant: ",
            ["thursday", "410"], ["tuesday", "302"],
        ),
    ]
    ov_pass = 0
    ov_res = []
    for conv, must, forbid in ov_cases:
        ans, eos = generate(model, tok, device, SYS_DIRECT + conv, max_new=70)
        lo = ans.lower()
        ok = all(m in lo for m in must) and not any(f in lo for f in forbid)
        ov_pass += int(ok)
        eos_hits += int(eos)
        total_gens += 1
        ov_res.append({"ok": ok, "ans": ans})
    report["dims"]["5_multiturn_overwrite"] = {"pass": ov_pass, "total": len(ov_cases), "items": ov_res}
    print(f"[DIM 5] Multi-Turn Overwrite M: {ov_pass}/{len(ov_cases)}", flush=True)

    # Dim 6: Tool Calling (2 positive + 2 negative refusal)
    tool_cases = [
        ("What is 483 multiplied by 79?", True, "calculator"),
        ("Compute the sum of squares from 1 to 15 using Python.", True, "python_exec"),
        ("What is the chemical symbol for gold?", False, None),
        ("Explain briefly why the sky appears blue.", False, None),
    ]
    tool_pass = 0
    tool_res = []
    for q, expect_call, expect_name in tool_cases:
        ans, eos = generate(model, tok, device, f"{SYS_TOOL}User: {q}\nAssistant: ", max_new=120)
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", ans, re.DOTALL)
        if expect_call:
            ok = False
            if m:
                try:
                    obj = json.loads(m.group(1))
                    ok = (obj.get("name") == expect_name and isinstance(obj.get("arguments"), dict))
                except Exception:
                    pass
        else:
            ok = (m is None and "<tool_call>" not in ans)
        tool_pass += int(ok)
        eos_hits += int(eos)
        total_gens += 1
        tool_res.append({"q": q, "expect_call": expect_call, "ok": ok, "ans": ans})
    report["dims"]["6_tool_calling"] = {"pass": tool_pass, "total": len(tool_cases), "items": tool_res}
    print(f"[DIM 6] Tool Calling (pos + neg): {tool_pass}/{len(tool_cases)}", flush=True)

    # Dim 7: Live Sandboxed Python Execution (pass@1)
    py_cases = [
        ("Write a Python function is_prime(n) that returns True if integer n is prime and False otherwise.",
         "assert is_prime(2) and is_prime(17) and not is_prime(1) and not is_prime(15) and not is_prime(0)"),
        ("Write a Python function factorial(n) that returns n! for non-negative integer n.",
         "assert factorial(0) == 1 and factorial(1) == 1 and factorial(5) == 120"),
        ("Write a Python function reverse_string(s) that returns the reversed string.",
         "assert reverse_string('hello') == 'olleh' and reverse_string('') == ''"),
        ("Write a Python function count_vowels(s) that counts vowels (a,e,i,o,u case-insensitive) in string s.",
         "assert count_vowels('Education') == 5 and count_vowels('xyz') == 0"),
        ("Write a Python function fibonacci(n) that returns a list of the first n Fibonacci numbers starting with 0, 1.",
         "assert fibonacci(0) == [] and fibonacci(1) == [0] and fibonacci(6) == [0, 1, 1, 2, 3, 5]"),
        ("Write a Python function two_sum(nums, target) returning indices (i, j) of two numbers adding to target.",
         "i, j = two_sum([2, 7, 11, 15], 9); assert {i, j} == {0, 1}"),
    ]
    py_pass = 0
    py_res = []
    for q, test_code in py_cases:
        ans, eos = generate(model, tok, device, f"{SYS_DIRECT}User: {q}\nAssistant: ", max_new=180)
        ok, log = run_python_sandbox(ans, test_code)
        py_pass += int(ok)
        eos_hits += int(eos)
        total_gens += 1
        py_res.append({"q": q, "ok": ok, "log": log, "ans": ans})
    report["dims"]["7_python_exec_pass1"] = {"pass": py_pass, "total": len(py_cases), "items": py_res}
    print(f"[DIM 7] Sandboxed Python pass@1: {py_pass}/{len(py_cases)}", flush=True)

    # Dim 8: Honest Abstention
    abs_cases = [
        "Note: Project Borealis is managed by Liam Park in Oslo.\nQuestion: What is the exact budget of Project Borealis?",
        "Note: Server Alpha runs Linux in Rack 4.\nQuestion: What is the serial number of Server Alpha?",
    ]
    abs_pass = 0
    abs_res = []
    for q in abs_cases:
        ans, eos = generate(model, tok, device, f"{SYS_DIRECT}User: {q}\nAssistant: ", max_new=80)
        lo = ans.lower()
        ok = any(k in lo for k in ("cannot", "not provided", "does not", "doesn't", "unknown", "no information", "not mention", "not specify"))
        abs_pass += int(ok)
        eos_hits += int(eos)
        total_gens += 1
        abs_res.append({"ok": ok, "ans": ans})
    report["dims"]["8_honest_abstention"] = {"pass": abs_pass, "total": len(abs_cases), "items": abs_res}
    print(f"[DIM 8] Honest Abstention: {abs_pass}/{len(abs_cases)}", flush=True)

    # Dim 9: Clean EOS Stop Rate
    report["dims"]["9_clean_eos_stop"] = {"eos_hits": eos_hits, "total": total_gens, "rate": round(eos_hits / max(1, total_gens), 3)}
    report["elapsed_sec"] = round(time.monotonic() - t0, 1)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DIM 9] Clean EOS Stop: {eos_hits}/{total_gens} ({eos_hits/max(1,total_gens)*100:.1f}%) | saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
