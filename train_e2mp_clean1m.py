"""Standalone runtime shim for E2-MP Spiking v5.

Loads the SmolLM2 (Apache-2.0) tokenizer from local `./tokenizer` if present,
or from `E2MP_TOKENIZER` / `HuggingFaceTB/SmolLM2-360M` automatically.
"""
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer

ROOT = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent))


class _E:
    @staticmethod
    def init_runtime():
        tok_override = os.environ.get("E2MP_TOKENIZER", "").strip()
        local_tok = ROOT / "tokenizer"
        if tok_override:
            tok = AutoTokenizer.from_pretrained(tok_override)
        elif local_tok.is_dir():
            tok = AutoTokenizer.from_pretrained(str(local_tok), local_files_only=True)
        else:
            tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        L = SimpleNamespace(TOK=tok, DEV=dev)
        return L, None, None, None


E = _E()
