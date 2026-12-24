#!/usr/bin/env python3
"""
思考原子 (Thinking Atom) — E2-MP Spiking v5 (335M) Interactive Web QA Server
Editorial aesthetic sibling to http://127.0.0.1:8485/.
Zero third-party web framework dependencies (Python 3 stdlib + PyTorch).

Features:
  - True O(1) persistent streaming M state (1.31 MB) across multi-turn sessions
  - Dual-mode: Direct vs concise <think>...</think> CoT
  - Real live tool execution: AST-safe calculator + isolated subprocess python_exec
  - Real-time Server-Sent Events (SSE) token streaming + 14-layer ALIF firing-rate telemetry
  - Auto-selects best checkpoint (or explicit --ckpt), supports GPU or --cpu

Usage on Server 23:
  python3 -u ./e2mp_v5_web_qa.py \
      --ckpt /path/to/MODEL.pt --host 0.0.0.0 --port 8486
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import mimetypes
import operator
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_e2mp_clean1m as T
import e2mp_v5_model as V5

STATIC_DIR = ROOT / "qa_static"
EOS_ID = 0

SYS_DIRECT = (
    "System: You are E2-MP v5, a polite, concise, and well-structured scholarly assistant. "
    "Answer clearly and accurately.\n"
)
SYS_THINK = (
    "System: You are E2-MP v5, a scholarly assistant. "
    "Think step by step concisely inside <think>...</think>, then give a clear final answer.\n"
)
TOOLS_JSON = json.dumps([
    {
        "name": "calculator",
        "description": "Evaluate an exact arithmetic expression.",
        "parameters": {"expression": "string"},
    },
    {
        "name": "python_exec",
        "description": "Run a short Python snippet and return stdout.",
        "parameters": {"code": "string"},
    },
])
SYS_TOOL = (
    "System: You are E2-MP v5, a scholarly assistant with access to tools.\n"
    f"Available tools:\n{TOOLS_JSON}\n"
    'When a tool is needed, emit:\n<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>\n'
    "If no tool is needed or no available tool applies, answer directly without calling a tool.\n"
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# ------------------------------------------------------------------ Safe Live Tools
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "pow": pow,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast_math(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_math(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS and isinstance(_SAFE_FUNCS[node.id], (int, float)):
        return _SAFE_FUNCS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast_math(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_ast_math(node.left)
        right = _eval_ast_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return _SAFE_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn = _SAFE_FUNCS[node.func.id]
        if callable(fn):
            args = [_eval_ast_math(a) for a in node.args]
            return fn(*args)
    raise ValueError("Unsupported expression")


def run_calculator(expr: str) -> dict[str, Any]:
    try:
        clean = str(expr).replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "").strip()
        tree = ast.parse(clean, mode="eval")
        val = _eval_ast_math(tree)
        if isinstance(val, float) and val.is_integer() and abs(val) < 1e15:
            val = int(val)
        elif isinstance(val, float):
            val = round(val, 8)
        return {"result": val}
    except Exception as exc:
        return {"error": str(exc)}


def run_python_sandbox(code: str) -> dict[str, Any]:
    code_s = str(code or "").strip()
    if not code_s:
        return {"error": "Empty code"}
    banned = ("os.system", "subprocess", "shutil.rmtree", "open(", "__import__", "socket", "urllib", "requests")
    for b in banned:
        if b in code_s:
            return {"error": f"Disallowed operation in sandbox: {b}"}
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code_s + "\n")
        path = tf.name
    try:
        p = subprocess.run(
            [sys.executable, "-I", path],
            capture_output=True,
            text=True,
            timeout=4,
        )
        out = p.stdout.strip()
        err = p.stderr.strip()
        if p.returncode == 0:
            return {"stdout": out[:1200] if out else "(no output)"}
        return {"error": (err or out or f"Exit {p.returncode}")[:600]}
    except subprocess.TimeoutExpired:
        return {"error": "Execution timed out (4s limit)"}
    except Exception as exc:
        return {"error": str(exc)}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "calculator":
        return run_calculator(arguments.get("expression") or arguments.get("expr") or "")
    if name == "python_exec":
        return run_python_sandbox(arguments.get("code") or "")
    return {"error": f"Unknown tool: {name}"}


# ------------------------------------------------------------------ Streaming O(1) Engine
class SessionMemory:
    def __init__(self, sid: str, mode: str, use_tools: bool, state: Any):
        self.sid = sid
        self.mode = mode
        self.use_tools = use_tools
        self.state = state
        self.turns = 0
        self.total_tokens = 0
        self.recent_ids: list[int] = []
        self.last_used = time.time()


class ThinkingAtomEngine:
    def __init__(self, ckpt_path: Path, force_cpu: bool = False):
        if force_cpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        L, _, _, _ = T.E.init_runtime()
        self.device = L.DEV
        self.tok = L.TOK
        self.ckpt_path = ckpt_path.resolve()

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.model = V5.E2MPSpikingV5(dropout=0.0, chk=8).to(self.device)
        self.model.load_state_dict(ck["model"] if "model" in ck else ck)
        self.model.eval()

        self.ckpt_step = ck.get("step")
        self.ckpt_edu_ce = ck.get("edu_ce")
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.lock = threading.Lock()
        self.sessions: dict[str, SessionMemory] = {}
        self.catalog = discover_checkpoints(self.ckpt_path)
        self.active_id = self._resolve_id(self.ckpt_path)
        print(
            f"[ThinkingAtom] Loaded {self.ckpt_path.name} ({self.n_params:,} params, step={self.ckpt_step}) on {self.device}",
            flush=True,
        )

    def _resolve_id(self, path: Path) -> str:
        rp = path.resolve()
        for item in self.catalog:
            if Path(item["path"]).resolve() == rp:
                return item["id"]
        return "custom"

    def list_models(self) -> dict[str, Any]:
        with self.lock:
            self.catalog = discover_checkpoints(self.ckpt_path)
            self.active_id = self._resolve_id(self.ckpt_path)
            return {
                "active_id": self.active_id,
                "active_ckpt": self.ckpt_path.name,
                "models": [
                    {"id": it["id"], "label": it["label"], "ckpt": Path(it["path"]).name}
                    for it in self.catalog
                ],
            }

    def switch_model(self, model_id: str) -> dict[str, Any]:
        with self.lock:
            self.catalog = discover_checkpoints(self.ckpt_path)
            target = next((it for it in self.catalog if it["id"] == model_id), None)
            if target is None:
                raise ValueError(f"Unknown model id: {model_id}")
            new_path = Path(target["path"]).resolve()
            if new_path != self.ckpt_path:
                t0 = time.monotonic()
                ck = torch.load(new_path, map_location="cpu", weights_only=False)
                self.model.load_state_dict(ck["model"] if "model" in ck else ck)
                self.model.eval()
                self.ckpt_path = new_path
                self.ckpt_step = ck.get("step")
                self.ckpt_edu_ce = ck.get("edu_ce")
                self.sessions.clear()
                print(
                    f"[ThinkingAtom] Hot-switched -> {new_path.name} (step={self.ckpt_step}) in {time.monotonic()-t0:.2f}s",
                    flush=True,
                )
            self.active_id = target["id"]
            return {
                "ok": True,
                "active_id": self.active_id,
                "active_label": target["label"],
                "active_ckpt": self.ckpt_path.name,
            }

    def _system_prompt(self, mode: str, use_tools: bool) -> str:
        if mode == "tool" or use_tools:
            return SYS_TOOL
        return SYS_THINK if mode == "think" else SYS_DIRECT

    @torch.no_grad()
    def _prefill_tokens(self, sess: SessionMemory, token_ids: list[int]) -> torch.Tensor:
        z = None
        for tid in token_ids:
            sess.state, z, _ = self.model.step_infer(
                sess.state, torch.tensor([tid], device=self.device)
            )
            sess.total_tokens += 1
            sess.recent_ids.append(tid)
        if len(sess.recent_ids) > 128:
            sess.recent_ids = sess.recent_ids[-128:]
        return z

    def _get_or_init_session(self, sid: str, mode: str, use_tools: bool) -> tuple[SessionMemory, bool]:
        # Prune idle sessions > 2h (keep max 12 sessions = <16 MB state!)
        now = time.time()
        for k in list(self.sessions.keys()):
            if now - self.sessions[k].last_used > 7200:
                del self.sessions[k]
        if len(self.sessions) > 12 and sid not in self.sessions:
            oldest = min(self.sessions.keys(), key=lambda k: self.sessions[k].last_used)
            del self.sessions[oldest]

        sess = self.sessions.get(sid)
        reset_happened = False
        if sess is None or sess.mode != mode or sess.use_tools != use_tools:
            st = self.model.init_state(1, self.device)
            sess = SessionMemory(sid, mode, use_tools, st)
            sys_ids = [EOS_ID] + self.tok.encode(self._system_prompt(mode, use_tools))
            self._prefill_tokens(sess, sys_ids)
            self.sessions[sid] = sess
            reset_happened = True
        sess.last_used = now
        return sess, reset_happened

    def reset_session(self, sid: str) -> None:
        with self.lock:
            self.sessions.pop(sid, None)

    def info(self) -> dict[str, Any]:
        return {
            "name": "思考原子",
            "subtitle": "一个像人一样思考的机器",
            "arch": "E2-MP Spiking v5 (0-Attention · Hard 0/1 ALIF · 4-Bank Delta-Rule M)",
            "params_m": round(self.n_params / 1e6, 1),
            "m_state_mb": 1.31,
            "ckpt": self.ckpt_path.name,
            "ckpt_step": self.ckpt_step,
            "device": str(self.device),
            "build": compute_build_tag(),
        }

    @torch.no_grad()
    def stream_turn(
        self,
        sid: str,
        user_msg: str,
        mode: str = "think",
        use_tools: bool = True,
        temperature: float = 0.0,
        top_p: float = 0.9,
        max_new: int = 384,
        rep_pen: float = 1.03,
    ):
        """Generator yielding SSE dicts: {'type': 'token'|'tool'|'done'|'meta', ...}."""
        with self.lock:
            t0 = time.monotonic()
            sess, is_new = self._get_or_init_session(sid, mode, use_tools)
            turn_ids = self.tok.encode(f"User: {user_msg.strip()}\nAssistant: ")
            z = self._prefill_tokens(sess, turn_ids)
            yield {
                "type": "meta",
                "sid": sid,
                "is_new_session": is_new,
                "turns": sess.turns + 1,
                "context_tokens": sess.total_tokens,
            }

            all_spk_sums = [0.0] * 14
            total_gen = 0
            tool_rounds = 0
            max_tool_rounds = 2 if use_tools else 0

            while True:
                round_out_ids: list[int] = []
                prev_text = ""
                tool_triggered = None

                for _ in range(max_new):
                    lg = z[0].clone()
                    if rep_pen > 1.0 and round_out_ids:
                        for tid in set(round_out_ids[-56:]):
                            lg[tid] = lg[tid] / rep_pen if lg[tid] > 0 else lg[tid] * rep_pen

                    if temperature <= 0.01:
                        nxt = int(lg.argmax(-1).item())
                    else:
                        probs = torch.softmax(lg / temperature, dim=-1)
                        sp, si = torch.sort(probs, descending=True)
                        keep = torch.cumsum(sp, dim=-1) <= top_p
                        keep[0] = True
                        sp = sp * keep.float()
                        sp = sp / sp.sum()
                        nxt = int(si[torch.multinomial(sp, 1).item()].item())

                    sess.state, z, srs = self.model.step_infer(
                        sess.state, torch.tensor([nxt], device=self.device), aux=True
                    )
                    sess.total_tokens += 1
                    sess.recent_ids.append(nxt)
                    if len(sess.recent_ids) > 128:
                        sess.recent_ids = sess.recent_ids[-128:]

                    if srs:
                        for li, sr in enumerate(srs[:14]):
                            all_spk_sums[li] += float(sr.item())
                    total_gen += 1

                    if nxt == EOS_ID:
                        break

                    round_out_ids.append(nxt)
                    cur_text = self.tok.decode(round_out_ids, skip_special_tokens=True)
                    delta = cur_text[len(prev_text) :]
                    if delta:
                        prev_text = cur_text
                        yield {"type": "token", "text": delta}

                    # Detect complete <tool_call>...</tool_call> and execute live!
                    if use_tools and tool_rounds < max_tool_rounds and "</tool_call>" in cur_text:
                        m = TOOL_CALL_RE.search(cur_text)
                        if m:
                            try:
                                obj = json.loads(m.group(1))
                                tname = str(obj.get("name", ""))
                                targs = obj.get("arguments") or {}
                                if isinstance(targs, str):
                                    targs = json.loads(targs)
                                tool_triggered = (tname, targs)
                                break
                            except Exception:
                                pass

                if tool_triggered is not None:
                    tool_rounds += 1
                    tname, targs = tool_triggered
                    res = execute_tool(tname, targs)
                    res_json = json.dumps(res, ensure_ascii=False)
                    yield {"type": "tool", "name": tname, "arguments": targs, "result": res}
                    # Feed tool response seamlessly into live O(1) M state (exact SFT EOS boundary!)
                    tool_seg = [EOS_ID] + self.tok.encode(f"<tool_response>\n{res_json}\n</tool_response>\nAssistant: ")
                    z = self._prefill_tokens(sess, tool_seg)
                    continue

                # Ensure clean turn delimiter in M state if generation stopped before EOS
                if not round_out_ids or sess.recent_ids[-1] != EOS_ID:
                    self._prefill_tokens(sess, [EOS_ID])
                break

            sess.turns += 1
            elapsed = max(1e-3, time.monotonic() - t0)
            spk_pct = [round((s / max(1, total_gen)) * 100.0, 1) for s in all_spk_sums]
            yield {
                "type": "done",
                "sid": sid,
                "turns": sess.turns,
                "context_tokens": sess.total_tokens,
                "gen_tokens": total_gen,
                "elapsed_sec": round(elapsed, 2),
                "tok_per_sec": round(total_gen / elapsed, 1),
                "spk_pct": spk_pct,
                "spk_mean": round(sum(spk_pct) / max(1, len(spk_pct)), 1),
            }


def compute_build_tag() -> str:
    h = hashlib.sha1()
    if STATIC_DIR.is_dir():
        for p in sorted(STATIC_DIR.glob("*")):
            if p.is_file():
                h.update(p.name.encode())
                h.update(p.read_bytes())
    return h.hexdigest()[:8]


ENGINE: ThinkingAtomEngine | None = None


class QAHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        if os.environ.get("QA_DEBUG"):
            super().log_message(format, *args)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, head_only: bool = False) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        ctype, _ = mimetypes.guess_type(str(path))
        if ctype is None:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def do_HEAD(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", head_only=True)
            return
        rel = path.lstrip("/")
        if "/" in rel or "\\" in rel or rel.startswith("."):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        self._send_file(STATIC_DIR / rel, head_only=True)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/info":
            assert ENGINE is not None
            self._send_json(ENGINE.info())
            return
        if path == "/api/models":
            assert ENGINE is not None
            self._send_json(ENGINE.list_models())
            return
        if path == "/api/health":
            self._send_json({"status": "ok", "build": compute_build_tag()})
            return
        if path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html")
            return
        rel = path.lstrip("/")
        if "/" in rel or "\\" in rel or rel.startswith("."):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        self._send_file(STATIC_DIR / rel)

    def do_POST(self) -> None:
        assert ENGINE is not None
        path = urlparse(self.path).path
        ln = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(ln) if ln > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Invalid JSON"}, status=400)
            return

        if path == "/api/reset":
            sid = str(body.get("sid") or "")
            if sid:
                ENGINE.reset_session(sid)
            self._send_json({"ok": True})
            return

        if path == "/api/model":
            mid = str(body.get("id") or "").strip()
            if not mid:
                self._send_json({"error": "Missing model id"}, status=400)
                return
            try:
                res = ENGINE.switch_model(mid)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if path == "/api/chat/stream":
            msg = str(body.get("message") or "").strip()
            if not msg:
                self._send_json({"error": "Empty message"}, status=400)
                return
            sid = str(body.get("sid") or uuid.uuid4().hex[:12])
            raw_mode = str(body.get("mode") or "direct")
            mode = raw_mode if raw_mode in ("direct", "think", "tool") else "direct"
            use_tools = (mode == "tool") or bool(body.get("tools", False))
            temp = float(body.get("temperature", 0.0))
            max_new = max(32, min(768, int(body.get("max_new", 384))))

            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            try:
                for ev in ENGINE.stream_turn(
                    sid=sid,
                    user_msg=msg,
                    mode=mode,
                    use_tools=use_tools,
                    temperature=temp,
                    max_new=max_new,
                ):
                    chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                err_ev = f"data: {json.dumps({'type': 'error', 'error': str(exc)}, ensure_ascii=False)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(err_ev)
                    self.wfile.flush()
                except Exception:
                    pass
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def discover_checkpoints(active_path: Path | None = None) -> list[dict[str, str]]:
    base = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent)) / "runs"
    specs = [
        ("sft_v2", "SFT v2（零串味精修）", base / "e2mp_v5_spiking_335m_sft_v2_20261223/MODEL_v5_sft_v2_best.pt"),
        ("soup_a35", "SOUP a35（RLVR融合）", base / "e2mp_v5_spiking_335m_rlvr_20261223/MODEL_v5_soup_a35.pt"),
        ("rlvr", "RLVR 纯版（step 160）", base / "e2mp_v5_spiking_335m_rlvr_20261223/MODEL_v5_rlvr_best.pt"),
        ("sft_v1", "SFT v1（1.5k）", base / "e2mp_v5_spiking_335m_sft_20261223/MODEL_v5_sft_best.pt"),
        ("orpo", "ORPO（1.6k）", base / "e2mp_v5_spiking_335m_dpo_20261223/MODEL_v5_dpo_best.pt"),
        ("base_14p5b", "14.55B 底座（未微调）", base / "e2mp_v5_spiking_335m_optC_14p5b_20261219/MODEL_v5_optC_best_edu.pt"),
    ]
    out: list[dict[str, str]] = []
    seen: set[Path] = set()
    for mid, label, p in specs:
        if p.exists():
            rp = p.resolve()
            out.append({"id": mid, "label": label, "path": str(rp)})
            seen.add(rp)
    if active_path is not None and active_path.exists():
        rp = active_path.resolve()
        if rp not in seen:
            out.insert(0, {"id": "custom", "label": active_path.name, "path": str(rp)})
    return out


def pick_default_ckpt() -> Path:
    base = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent)) / "runs"
    candidates = [
        base / "e2mp_v5_spiking_335m_sft_v2_20261223/MODEL_v5_sft_v2_best.pt",
        base / "e2mp_v5_spiking_335m_rlvr_20261223/MODEL_v5_soup_a35.pt",
        base / "e2mp_v5_spiking_335m_sft_20261223/MODEL_v5_sft_best.pt",
        base / "e2mp_v5_spiking_335m_dpo_20261223/MODEL_v5_dpo_best.pt",
        base / "e2mp_v5_spiking_335m_optC_14p5b_20261219/MODEL_v5_optC_best_edu.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def main() -> None:
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8486)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    ckpt = Path(args.ckpt) if args.ckpt else pick_default_ckpt()
    ENGINE = ThinkingAtomEngine(ckpt, force_cpu=args.cpu)
    httpd = ThreadingHTTPServer((args.host, args.port), QAHandler)
    print(f"[ThinkingAtom] Listening on http://{args.host}:{args.port}/ (ckpt={ckpt.name})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
