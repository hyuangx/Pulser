"""Pulser v6 — Bilingual High-Knowledge, Sparse MoM (63–189 MB M) & Chunkwise Tensor Core Spiking Architecture.

Zero Attention, Constant O(1) Inference State, Apache-2.0 Self-Contained.

Core Architectural Upgrades over Pulser v5:
  1. 65,536 Bilingual (CN + EN + Code) Vocab (uint16-aligned, native <think>/<tool_call> IDs).
  2. Sparse Mixture-of-Memories (MoM) — Breaks BOTH the SRAM Wall and Long-Context Interference Wall:
       - Each Memory Bank holds 1 Always-On Shared Working Slot + E Routed Episodic Slots (Top-k).
       - Inactive episodic slots are 100% FROZEN (exact decay = 1.0, zero compute, zero forgetting!)
         so topic/entity memories survive tens of thousands of distracting tokens intact.
       - Total O(1) Fast-Weight State M scales to 62.9 MB – 188.7 MB (80x – 240x Pulser v5!)
         while active FLOPs per token stay strictly constant O(n_shared + top_k)!
  3. Chunkwise Parallel Tensor Core Gated Delta-Rule Kernel (WY Representation, Fixed & Varlen):
       - Runs on Blackwell Tensor Cores at flat throughput from T=2048 up to T=16384+ (no serial collapse!).
       - Supports K, V in {64, 128, 256} without SM register spilling.
  4. Contractive Negative-Eigenvalue Householder Delta-Rule:
       eta = decay * (1.95 * sigmoid(eta_raw)) -> eigenvalues in (-0.95*d, +d), strictly |lambda| < 1!
  5. Ultra-Long Retention Ceiling:
       decay in [0.80, 0.99995] (~14,000-token half-life even inside active slots!).
  6. Depthwise Causal ShortConv (k=4) on BOTH ALIF inputs AND M's (k, q, v) projections.
  7. Thickened SwiGLU Slow-Weight Knowledge Store P (~283M in 18L, ~425M in 20L Pro).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_HERE = Path(__file__).resolve().parent
for p in (_HERE, _HERE.parent, Path("/home/huang/filetank/news2")):
    if (p / "e2mp_v4_model.py").exists():
        sys.path.insert(0, str(p))
        break

from e2mp_v4_model import norm_vec, SwiGLUV4, ALIFColumnLayerV4
from pulser_v6_mom import CausalShortConv1d, MoMDeltaMemBankV6


class _ZeroRecomputeChunkedLMLossFn(torch.autograd.Function):
    """Exact Chunked LM-Head + Lexical Copy Gate + Cross-Entropy Loss (ZERO recompute, -14 GB VRAM!).

    Avoids materializing [B*T, 65536] FP32 logits (4.3 GB) or double BF16 z_main/z_copy (4.3 GB)
    by fusing forward loss + exact softmax backward gradient chunk-by-chunk (chunk_size=2048).
    """
    @staticmethod
    def forward(
        ctx,
        h_fin: torch.Tensor,      # [N, D] BF16/FP32
        r_norm: torch.Tensor,     # [N, D] BF16/FP32 (already unit-normalized!)
        g_copy: torch.Tensor,     # [N, 1] BF16/FP32
        emb_w: torch.Tensor,      # [V, D]
        emb_norm: torch.Tensor,   # [V, D]
        out_bias: torch.Tensor,   # [V]
        targets: torch.Tensor,    # [N] int64
        chunk_size: int,
    ) -> torch.Tensor:
        N, D = h_fin.shape
        dt = h_fin.dtype
        w_dt = emb_w.to(dt)
        en_dt = emb_norm.to(dt)
        b_dt = out_bias.to(dt)

        dh = torch.empty_like(h_fin)
        dr = torch.empty_like(r_norm)
        dg = torch.empty_like(g_copy)
        dw = torch.zeros_like(emb_w, dtype=torch.float32)
        den = torch.zeros_like(emb_norm, dtype=torch.float32)
        db = torch.zeros_like(out_bias, dtype=torch.float32)

        valid_mask = targets != -100
        n_valid = int(valid_mask.sum().item())
        inv_n = 1.0 / max(1, n_valid)
        total_loss = torch.zeros((), device=h_fin.device, dtype=torch.float32)

        for i in range(0, N, chunk_size):
            j = min(i + chunk_size, N)
            hc = h_fin[i:j]
            rc = r_norm[i:j]
            gc = g_copy[i:j]
            tc = targets[i:j]
            vm = valid_mask[i:j]

            # Exact logits = h_fin @ W^T + bias + g_copy * (r_norm @ emb_norm^T)
            z_copy_base = F.linear(rc, en_dt)                      # [c, V] dt
            logits = (F.linear(hc, w_dt, b_dt) + gc * z_copy_base).float()

            # Exact cross-entropy loss & dlogits = (softmax(logits) - one_hot(t)) / n_valid
            log_probs = F.log_softmax(logits, dim=-1)
            safe_t = tc.clamp_min(0)
            nll = -log_probs.gather(1, safe_t.unsqueeze(1)).squeeze(1)
            total_loss = total_loss + (nll * vm.float()).sum()

            dlogits = log_probs.exp()                              # [c, V] FP32
            dlogits.scatter_add_(1, safe_t.unsqueeze(1), -vm.float().unsqueeze(1))
            dlogits.mul_(vm.float().unsqueeze(1) * inv_n)

            # Backward grads for this chunk (Tensor Core BF16 matmuls, ZERO logits stored!)
            dl_dt = dlogits.to(dt)
            dh[i:j] = torch.matmul(dl_dt, w_dt)
            dw.add_(torch.matmul(dl_dt.transpose(0, 1), hc).float())
            db.add_(dlogits.sum(dim=0))

            dg[i:j] = (dlogits * z_copy_base.float()).sum(dim=-1, keepdim=True).to(dt)
            dl_gc = (dlogits * gc.float()).to(dt)
            dr[i:j] = torch.matmul(dl_gc, en_dt)
            den.add_(torch.matmul(dl_gc.transpose(0, 1), rc).float())

        ctx.save_for_backward(
            dh, dr, dg,
            dw.to(emb_w.dtype), den.to(emb_norm.dtype), db.to(out_bias.dtype),
        )
        return total_loss * inv_n

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        dh, dr, dg, dw, den, db = ctx.saved_tensors
        if grad_loss.item() != 1.0:
            s = grad_loss.to(dh.dtype)
            sf = grad_loss.to(dw.dtype)
            dh, dr, dg = dh * s, dr * s, dg * s
            dw, den, db = dw * sf, den * sf, db * sf
        return dh, dr, dg, dw, den, db, None, None


class PulserV6(nn.Module):
    """Pulser v6: Bilingual Hard-Spiking Architecture with Sparse MoM + Chunkwise Tensor Core Delta-Rule."""

    PRESETS = {
        # Dense Chunkwise baselines (1 shared slot, 0 routed)
        "v6-sweet": dict(
            vocab=65536, d_model=1280, d_ffn=4096, n_layers=18,
            n_heads=20, k_dim=128, v_dim=64, mem_stride=3,
            n_shared=1, n_routed=0, top_k=0,
        ),
        "v6-balanced": dict(
            vocab=65536, d_model=1280, d_ffn=4096, n_layers=18,
            n_heads=20, k_dim=128, v_dim=64, mem_stride=2,
            n_shared=1, n_routed=0, top_k=0,
        ),
        "v6-pro": dict(
            vocab=65536, d_model=1536, d_ffn=4608, n_layers=20,
            n_heads=24, k_dim=128, v_dim=64, mem_stride=2,
            n_shared=1, n_routed=0, top_k=0,
        ),
        # Sparse Mixture-of-Memories (MoM) flagships — 63 MB to 189 MB constant O(1) state!
        "v6-mom-sweet": dict(
            vocab=65536, d_model=1280, d_ffn=4096, n_layers=18,
            n_heads=20, k_dim=128, v_dim=64, mem_stride=3,
            n_shared=1, n_routed=15, top_k=1,   # 6 Banks x 16 slots = 62.91 MB M (80x v5!)
        ),
        "v6-mom-mega": dict(
            vocab=65536, d_model=1280, d_ffn=4096, n_layers=18,
            n_heads=20, k_dim=128, v_dim=64, mem_stride=2,
            n_shared=1, n_routed=15, top_k=1,   # 9 Banks x 16 slots = 94.37 MB M (120x v5!)
        ),
        # Official Flagship Preset: Pulser V6mom (523.5M + 188.74 MB Key-Addressed MoM v2 = 240x v5!)
        "V6mom": dict(
            vocab=65536, d_model=1280, d_ffn=4096, n_layers=18,
            n_heads=20, k_dim=128, v_dim=64, mem_stride=2,
            n_shared=1, n_routed=31, top_k=1,   # 9 Banks x 32 slots = 188.74 MB M (240x v5!)
        ),
        "v6-mom-ultra": dict(
            vocab=65536, d_model=1280, d_ffn=4096, n_layers=18,
            n_heads=20, k_dim=128, v_dim=64, mem_stride=2,
            n_shared=1, n_routed=31, top_k=1,   # alias of V6mom
        ),
        "v6-mom-pro": dict(
            vocab=65536, d_model=1536, d_ffn=4608, n_layers=20,
            n_heads=24, k_dim=128, v_dim=64, mem_stride=2,
            n_shared=1, n_routed=15, top_k=1,   # 10 Banks x 16 slots = 125.83 MB M (160x v5!)
        ),
    }

    def __init__(
        self,
        vocab: int = 65536,
        d_model: int = 1280,
        d_ffn: int = 4096,
        n_layers: int = 18,
        n_heads: int = 20,
        k_dim: int = 128,
        v_dim: int = 64,
        mem_stride: int = 2,
        n_shared: int = 1,
        n_routed: int = 15,
        top_k: int = 1,
        dropout: float = 0.05,
        grad_checkpoint: bool | str = False,
    ):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.k_dim = k_dim
        self.v_dim = v_dim
        self.n_shared = n_shared
        self.n_routed = n_routed
        self.top_k = top_k if n_routed > 0 else 0
        self.grad_checkpoint = grad_checkpoint
        res_scale = 1.0 / math.sqrt(2.0 * n_layers)

        self.emb = nn.Embedding(vocab, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.emb_drop = nn.Dropout(dropout)

        # Every layer gets a local causal ShortConv(k=4) + Hard 0/1 ALIF Cortical Column + Wide SwiGLU
        self.alif_convs = nn.ModuleList([CausalShortConv1d(d_model, kernel_size=4) for _ in range(n_layers)])
        self.alifs = nn.ModuleList([
            ALIFColumnLayerV4(
                d_model, 32,
                decay_lo=-0.8 + 4.4 * (l / max(1, n_layers - 1)),
                decay_hi=1.2 + 4.6 * (l / max(1, n_layers - 1)),
                res_scale=res_scale, dropout=dropout,
            )
            for l in range(n_layers)
        ])
        self.ffns = nn.ModuleList([
            SwiGLUV4(d_model, d_ffn, dropout=dropout, res_scale=res_scale)
            for _ in range(n_layers)
        ])

        # Sparse MoM + Chunkwise Tensor Core Memory Banks
        mem_layer_idxs = list(range(mem_stride - 1, n_layers, mem_stride))
        if mem_layer_idxs[-1] != n_layers - 1:
            mem_layer_idxs[-1] = n_layers - 1
        self.mem_layers = {li: bi for bi, li in enumerate(mem_layer_idxs)}
        n_banks = len(mem_layer_idxs)
        self.n_banks = n_banks
        self.last_bank_idx = n_banks - 1
        self.mems = nn.ModuleList([
            MoMDeltaMemBankV6(
                d_model, n_heads, k_dim, v_dim,
                n_shared=n_shared, n_routed=n_routed, top_k=top_k,
                decay_lo=0.8 + 2.4 * (bi / max(1, n_banks - 1)),
                decay_hi=3.2 + 3.2 * (bi / max(1, n_banks - 1)),
                lexical_mode=(bi == n_banks - 1),
                res_scale=res_scale, dropout=dropout,
            )
            for bi in range(n_banks)
        ])

        # Global Salience Topic Anchor M_topic injected into every 4th layer
        topic_layers = [l for l in range(3, n_layers, 4)]
        self.topic_sal = nn.Linear(d_model, 1)
        nn.init.zeros_(self.topic_sal.bias)
        self.topic_inject = nn.ModuleDict({str(l): nn.Linear(d_model, d_model, bias=False) for l in topic_layers})
        for m in self.topic_inject.values():
            nn.init.normal_(m.weight, std=0.01)

        # Direct anti-ghost lexical copy gate from final lexical Bank
        self.copy_gate_net = nn.Sequential(nn.Linear(d_model + 1, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.normal_(self.copy_gate_net[-1].weight, std=1e-2)
        nn.init.constant_(self.copy_gate_net[-1].bias, -2.5)
        self.copy_scale = nn.Parameter(torch.tensor(8.0))

        self.final_ln = nn.LayerNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(vocab))

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "PulserV6":
        cfg = dict(cls.PRESETS[name])
        cfg.update(overrides)
        return cls(**cfg)

    def cfg_dict(self):
        return {
            "arch": "Pulser-V6mom" if self.n_routed > 0 else "Pulser-V6",
            "vocab": self.vocab, "d_model": self.d_model,
            "d_ffn": self.d_ffn, "n_layers": self.n_layers, "n_banks": self.n_banks,
            "n_heads": self.n_heads, "k_dim": self.k_dim, "v_dim": self.v_dim,
            "n_shared": self.n_shared, "n_routed": self.n_routed, "top_k": self.top_k,
        }

    def m_state_bytes(self) -> int:
        return sum(m.state_bytes() for m in self.mems)

    def init_state(self, b: int, device: torch.device):
        conv_sts = [c.init_state(b, device) for c in self.alif_convs]
        alif_sts = [a.init_state(b, device) for a in self.alifs]
        mem_sts = [m.init_state(b, device) for m in self.mems]
        t_num = torch.zeros(b, self.d_model, device=device, dtype=torch.float32)
        t_den = torch.zeros(b, 1, device=device, dtype=torch.float32)
        return (conv_sts, alif_sts, mem_sts, t_num, t_den)

    def forward_seq(
        self,
        x_seq: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        use_bf16: bool = True,
        return_aux: bool = False,
        lm_chunk_size: int = 2048,
    ):
        B, T = x_seq.shape
        device = x_seq.device
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            emb_seq = self.emb(x_seq)
            h = self.emb_drop(emb_seq)
            sal = torch.sigmoid(self.topic_sal(emb_seq.float()))
            t_num = torch.cumsum(sal * emb_seq.float(), dim=1)
            t_den = torch.cumsum(sal, dim=1)
            t_num_prev = F.pad(t_num[:, :-1, :], (0, 0, 1, 0))
            t_den_prev = F.pad(t_den[:, :-1, :], (0, 0, 1, 0)).clamp_min(1e-4)
            topic_prev = (t_num_prev / t_den_prev).to(h.dtype)

        srs = []
        mom_aux_list = []
        r_lex = None
        gchk_mode = self.grad_checkpoint if self.training else False
        for l in range(self.n_layers):
            if gchk_mode in (True, "full"):
                def _run_layer(h_in, emb_in, topic_in, li=l):
                    extra = None
                    if str(li) in self.topic_inject:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            extra = self.topic_inject[str(li)](topic_in)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        h_conv = self.alif_convs[li].forward_seq(h_in)
                    h_sp, sr_l = self.alifs[li].forward_seq(h_conv, extra_drive=extra, use_bf16=use_bf16)
                    h_cur = h_in + (h_sp - h_conv)
                    r_m_l = None
                    aux_l = None
                    if li in self.mem_layers:
                        bi = self.mem_layers[li]
                        h_cur, r_m_l, aux_l = self.mems[bi].forward_seq(
                            h_cur, emb_seq=emb_in if bi == self.last_bank_idx else None, use_bf16=use_bf16
                        )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        h_cur = self.ffns[li](h_cur)
                    if r_m_l is None:
                        return h_cur, sr_l
                    return h_cur, sr_l, r_m_l, aux_l

                out_l = torch.utils.checkpoint.checkpoint(_run_layer, h, emb_seq, topic_prev, use_reentrant=False)
                if len(out_l) == 4:
                    h, sr, r_m, aux_l = out_l
                    mom_aux_list.append(aux_l)
                    if self.mem_layers.get(l) == self.last_bank_idx:
                        r_lex = r_m
                else:
                    h, sr = out_l
            else:
                # Fast path or selective "mem"-only checkpointing (never recomputes 18L ALIF + SwiGLU!)
                extra = None
                if str(l) in self.topic_inject:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        extra = self.topic_inject[str(l)](topic_prev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    h_conv = self.alif_convs[l].forward_seq(h)
                h_sp, sr = self.alifs[l].forward_seq(h_conv, extra_drive=extra, use_bf16=use_bf16)
                h = h + (h_sp - h_conv)
                if l in self.mem_layers:
                    bi = self.mem_layers[l]
                    emb_arg = emb_seq if bi == self.last_bank_idx else None
                    if gchk_mode == "mem":
                        def _run_mem(h_m, e_m, bank_idx=bi):
                            return self.mems[bank_idx].forward_seq(h_m, emb_seq=e_m, use_bf16=use_bf16)
                        h, r_m, aux_l = torch.utils.checkpoint.checkpoint(_run_mem, h, emb_arg, use_reentrant=False)
                    else:
                        h, r_m, aux_l = self.mems[bi].forward_seq(h, emb_seq=emb_arg, use_bf16=use_bf16)
                    mom_aux_list.append(aux_l)
                    if bi == self.last_bank_idx:
                        r_lex = r_m
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    h = self.ffns[l](h)
            srs.append(sr)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_fin = self.final_ln(h)
            r_norm_val = r_lex.float().square().mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(h_fin.dtype)
            g_copy = F.softplus(self.copy_scale).to(h_fin.dtype) * torch.sigmoid(
                self.copy_gate_net(torch.cat((h_fin, r_norm_val), dim=-1))
            )
            emb_norm = norm_vec(self.emb.weight.float(), dim=-1).to(h_fin.dtype)
            r_unit = norm_vec(r_lex.float(), dim=-1).to(h_fin.dtype)

            if targets is not None:
                # Zero-recompute Chunked LM-Head + z_copy + Cross-Entropy (-14 GB VRAM & faster!)
                ce_loss = _ZeroRecomputeChunkedLMLossFn.apply(
                    h_fin.reshape(B * T, self.d_model),
                    r_unit.reshape(B * T, self.d_model),
                    g_copy.reshape(B * T, 1),
                    self.emb.weight,
                    emb_norm,
                    self.out_bias,
                    targets.reshape(B * T),
                    lm_chunk_size,
                )
                mom_aux = (sum(mom_aux_list) / len(mom_aux_list)) if mom_aux_list else torch.zeros((), device=device)
                return (ce_loss, srs, mom_aux) if return_aux else ce_loss

            z_main = F.linear(h_fin, self.emb.weight, self.out_bias)
            z_copy = g_copy * F.linear(r_unit, emb_norm)
            logits = (z_main + z_copy).float().reshape(B * T, self.vocab)

        mom_aux = (sum(mom_aux_list) / len(mom_aux_list)) if mom_aux_list else torch.zeros((), device=device)
        return (logits, srs, mom_aux) if return_aux else logits

    def step_infer(self, full_st, tok: torch.Tensor, *, aux: bool = False):
        conv_sts, alif_sts, mem_sts, t_num, t_den = full_st
        emb_t = self.emb(tok).float()
        h = emb_t
        sal = torch.sigmoid(self.topic_sal(emb_t))
        topic_prev = t_num / t_den.clamp_min(1e-4)
        t_num_next = t_num + sal * emb_t
        t_den_next = t_den + sal

        new_conv_sts, new_alif_sts = [], []
        new_mem_sts = list(mem_sts)
        srs = []
        r_lex = None
        for l in range(self.n_layers):
            extra = self.topic_inject[str(l)](topic_prev) if str(l) in self.topic_inject else None
            h_conv, cst = self.alif_convs[l].step_infer(h, conv_sts[l])
            new_conv_sts.append(cst)
            h_sp, ast, sr = self.alifs[l].step_infer(h_conv, alif_sts[l], extra_drive=extra)
            h = h + (h_sp - h_conv)
            new_alif_sts.append(ast)
            if aux:
                srs.append(sr.detach())
            if l in self.mem_layers:
                bi = self.mem_layers[l]
                h, mst, r_m = self.mems[bi].step_infer(h, mem_sts[bi], emb_t=emb_t if bi == self.last_bank_idx else None)
                new_mem_sts[bi] = mst
                if bi == self.last_bank_idx:
                    r_lex = r_m
            h = self.ffns[l](h)

        h_fin = self.final_ln(h)
        z_main = F.linear(h_fin, self.emb.weight.float(), self.out_bias.float())
        r_norm_val = r_lex.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        g_copy = F.softplus(self.copy_scale.float()) * torch.sigmoid(
            self.copy_gate_net(torch.cat((h_fin, r_norm_val), dim=-1))
        )
        emb_norm = norm_vec(self.emb.weight.float(), dim=-1)
        z_copy = g_copy * F.linear(norm_vec(r_lex, dim=-1), emb_norm)
        logits = (z_main + z_copy).float()
        return (new_conv_sts, new_alif_sts, new_mem_sts, t_num_next, t_den_next), logits, (srs if aux else None)


if __name__ == "__main__":
    device = torch.device("cuda")
    torch.manual_seed(7)

    configs = [
        ("v6-balanced",  True, [(4, 2048), (1, 8192), (1, 16384)]),
        ("v6-mom-sweet", True, [(4, 2048), (2, 4096), (1, 8192), (1, 16384)]),
        ("v6-mom-mega",  True, [(4, 2048), (2, 4096), (1, 8192), (1, 16384)]),
        ("v6-mom-ultra", True, [(2, 4096), (1, 8192)]),
        ("v6-mom-pro",   True, [(2, 4096), (1, 8192)]),
    ]

    for preset, gchk, bs_list in configs:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        m = PulserV6.from_preset(preset, dropout=0.0, grad_checkpoint=gchk).to(device)
        m.eval()
        n_tot = sum(p.numel() for p in m.parameters())
        n_ffn = sum(p.numel() for p in m.ffns.parameters())
        m_mb = m.m_state_bytes() / 1e6
        slots = m.n_shared + m.n_routed
        print(
            f"\n=== {preset} | total={n_tot/1e6:.1f}M (SwiGLU={n_ffn/1e6:.1f}M) | "
            f"M_state={m_mb:.2f} MB ({m.n_banks}B x {slots}slots x {m.n_heads}H x {m.k_dim}x{m.v_dim}, "
            f"{m_mb/0.786432:.0f}x v5!) ===",
            flush=True,
        )

        # 1. Exact FP32 train vs O(1) streaming equivalence
        x = torch.randint(0, 65536, (2, 32), device=device)
        with torch.no_grad():
            lg_seq = m.forward_seq(x, use_bf16=False).view(2, 32, -1)
            st = m.init_state(2, device)
            outs = []
            for t in range(32):
                st, lg_t, _ = m.step_infer(st, x[:, t])
                outs.append(lg_t)
            lg_step = torch.stack(outs, dim=1)
        print(f"  FP32 TRAIN-vs-STREAM MAX ABS: {float((lg_seq - lg_step).abs().max()):.3e}", flush=True)

        # 2. Real Blackwell BF16+TF32 throughput benchmark (2K -> 16K!)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        for bs, seq_len in bs_list:
            xb = torch.randint(0, 65536, (bs, seq_len), device=device)
            yb = torch.randint(0, 65536, (bs, seq_len), device=device)
            torch.cuda.reset_peak_memory_stats()
            try:
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    lg, srs, mom_aux = m.forward_seq(xb, use_bf16=True, return_aux=True)
                    loss = (
                        F.cross_entropy(lg, yb.reshape(-1))
                        + 0.1 * sum((sr - 0.145).square() for sr in srs)
                        + 0.01 * mom_aux
                    )
                    loss.backward()
                    opt.step()
                torch.cuda.synchronize()
                t0 = time.monotonic()
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    lg, srs, mom_aux = m.forward_seq(xb, use_bf16=True, return_aux=True)
                    loss = (
                        F.cross_entropy(lg, yb.reshape(-1))
                        + 0.1 * sum((sr - 0.145).square() for sr in srs)
                        + 0.01 * mom_aux
                    )
                    loss.backward()
                    opt.step()
                torch.cuda.synchronize()
                dt = (time.monotonic() - t0) / 3.0
                mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(
                    f"  BENCH (BS={bs}, T={seq_len:5d}): {dt:.3f}s/step | {bs*seq_len/dt:8,.0f} tok/s "
                    f"({bs*seq_len/dt*86400/1e9:.2f}B tok/day) | peak_mem={mem_gb:.1f} GB",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError:
                print(f"  BENCH (BS={bs}, T={seq_len:5d}): OOM on 48GB", flush=True)
                torch.cuda.empty_cache()
        del m, opt
        torch.cuda.empty_cache()
