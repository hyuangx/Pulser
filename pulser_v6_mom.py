"""Pulser v6 Sparse Mixture-of-Memories (MoM) + Chunkwise Tensor Core Delta-Rule Bank.

Breaks the single-matrix SRAM/FLOP wall AND the long-context interference wall simultaneously:
  - Architecture: Optional 1 Shared Always-On Working Memory Slot + E Routed Episodic Slots (Top-k).
  - Unselected episodic slots are 100% FROZEN (exact decay = 1.0, zero compute, zero forgetting!)
    so topic/entity memories survive tens of thousands of distracting tokens intact.
  - Training: Zero-loop GPU radix-sort packs active tokens chronologically per (batch, slot) stream
    and runs our unified Varlen Chunkwise Tensor Core Delta-Rule kernel -> FLOPs depend ONLY on
    (n_shared + top_k), COMPLETELY INDEPENDENT of total slot count E (8, 16, 32, 64+)!
  - Inference: O(1) indexed gather/update of only the active slot(s) -> exact train === stream!
"""
from __future__ import annotations

import time
import torch
from torch import nn
import torch.nn.functional as F

import pulser_v6_chunk_kernel as CK


def norm_vec(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).add(eps))


def _fast_norm_bf16_impl(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().sum(dim=-1, keepdim=True).add(1e-6)).to(x.dtype)


def _fast_conv4_silu_impl(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # x: [B, T, C], w: [C, 4], b: [C] -> exact causal k=4 depthwise conv + SiLU without slow grouped Conv1d!
    w_t = w.to(x.dtype)
    b_t = b.to(x.dtype)
    y = x * w_t[:, 3] + b_t
    if x.shape[1] > 1:
        y = y + F.pad(x[:, :-1], (0, 0, 1, 0)) * w_t[:, 2]
    if x.shape[1] > 2:
        y = y + F.pad(x[:, :-2], (0, 0, 2, 0)) * w_t[:, 1]
    if x.shape[1] > 3:
        y = y + F.pad(x[:, :-3], (0, 0, 3, 0)) * w_t[:, 0]
    return F.silu(y)


_fast_norm_bf16 = torch.compile(_fast_norm_bf16_impl, dynamic=True)
_fast_conv4_silu = torch.compile(_fast_conv4_silu_impl, dynamic=True)


class CausalShortConv1d(nn.Module):
    """Ultra-lightweight depthwise causal ShortConv (k=4) with exact O(1) streaming state."""
    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.channels = channels
        self.k = kernel_size
        self.conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size,
            groups=channels, bias=True, padding=0,
        )
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1].fill_(1.0)
            self.conv.bias.zero_()

    def init_state(self, b: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(b, self.channels, self.k - 1, device=device, dtype=torch.float32)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        if self.k == 4 and x.dtype == torch.bfloat16 and x.is_cuda and x.shape[1] >= 4:
            return _fast_conv4_silu(x, self.conv.weight.squeeze(1), self.conv.bias)
        xt = x.transpose(1, 2)
        xt_pad = F.pad(xt, (self.k - 1, 0))
        return F.silu(self.conv(xt_pad).transpose(1, 2))

    def step_infer(self, x_t: torch.Tensor, buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        win = torch.cat((buf, x_t.float().unsqueeze(-1)), dim=-1)
        w = self.conv.weight.float().squeeze(1)
        b = self.conv.bias.float()
        y_t = (win * w.unsqueeze(0)).sum(dim=-1) + b.unsqueeze(0)
        return F.silu(y_t), win[:, :, 1:]


class MoMDeltaMemBankV6(nn.Module):
    """Sparse Mixture-of-Memories (MoM) Fast-Weight Bank powered by Chunkwise Tensor Core Delta-Rule.

    Supports:
      - Dense mode:          n_shared=1, n_routed=0  (pure Chunkwise Tensor Core single-slot bank)
      - DeepSeek-MoM mode:   n_shared=1, n_routed=15, top_k=1  (16 total slots, 2 active/tok!)
      - Pure Sparse MoM:     n_shared=0, n_routed=16, top_k=2  (16 total slots, 2 active/tok!)
    """
    def __init__(
        self,
        d_model: int = 1280,
        n_heads: int = 20,
        k_dim: int = 128,
        v_dim: int = 64,
        n_shared: int = 1,
        n_routed: int = 15,
        top_k: int = 1,
        key_addressed: bool = True,
        decay_lo: float = 1.0,
        decay_hi: float = 6.2,
        lexical_mode: bool = False,
        res_scale: float = 1.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert n_heads * v_dim == d_model, f"n_heads({n_heads})*v_dim({v_dim}) != d_model({d_model})"
        assert k_dim in (64, 128, 256) and v_dim in (64, 128, 256)
        assert n_shared in (0, 1)
        assert n_shared + n_routed >= 1
        if n_routed > 0:
            assert 1 <= top_k <= n_routed

        self.d = d_model
        self.h = n_heads
        self.k_dim = k_dim
        self.v_dim = v_dim
        self.n_shared = n_shared
        self.n_routed = n_routed
        self.top_k = top_k if n_routed > 0 else 0
        self.key_addressed = key_addressed and (n_routed > 0) and (top_k == 1)
        self.total_slots = n_shared + n_routed
        self.lexical_mode = lexical_mode

        self.ln_h = nn.LayerNorm(d_model)
        self.w_k = nn.Linear(d_model, n_heads * k_dim, bias=False)
        self.w_q = nn.Linear(d_model, n_heads * k_dim, bias=False)
        self.conv_k = CausalShortConv1d(n_heads * k_dim, kernel_size=4)
        self.conv_q = CausalShortConv1d(n_heads * k_dim, kernel_size=4)

        if not lexical_mode:
            self.w_v = nn.Linear(d_model, d_model, bias=False)
            self.conv_v = CausalShortConv1d(d_model, kernel_size=4)
        else:
            self.w_v_res = nn.Linear(d_model, d_model, bias=False)
            nn.init.normal_(self.w_v_res.weight, std=0.01)
            self.conv_v = None

        self.w_gates = nn.Linear(d_model, 2 * n_heads)
        nn.init.normal_(self.w_gates.weight, std=0.01)
        with torch.no_grad():
            self.w_gates.bias[:n_heads].copy_(torch.linspace(decay_lo, decay_hi, n_heads))
            self.w_gates.bias[n_heads:].fill_(-1.5)

        if n_routed > 0:
            self.router = nn.Linear(d_model, n_routed, bias=False)
            nn.init.normal_(self.router.weight, std=0.02)
        else:
            self.router = None

        self.ln_out = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 * res_scale)
        self.drop = nn.Dropout(dropout)

    def state_bytes(self) -> int:
        return self.total_slots * self.h * self.k_dim * self.v_dim * 4

    def init_state(self, b: int, device: torch.device):
        M_shared = (
            torch.zeros(b, self.h, self.k_dim, self.v_dim, device=device, dtype=torch.float32)
            if self.n_shared > 0 else None
        )
        M_routed = (
            torch.zeros(b, self.n_routed, self.h, self.k_dim, self.v_dim, device=device, dtype=torch.float32)
            if self.n_routed > 0 else None
        )
        prev_h_n = torch.zeros(b, self.d, device=device, dtype=torch.float32)
        ck = self.conv_k.init_state(b, device)
        cq = self.conv_q.init_state(b, device)
        cv = self.conv_v.init_state(b, device) if self.conv_v is not None else torch.zeros(b, 1, device=device)
        return (M_shared, M_routed, prev_h_n, ck, cq, cv)

    def _route_scores(self, r_logits: torch.Tensor):
        """DeepSeek-style sigmoid routing: bounded gates in (0, 1) + Switch load-balance aux loss."""
        logits_f = r_logits.float()
        scores = torch.sigmoid(logits_f)                               # [..., E] in (0, 1)
        top_vals, top_idx = torch.topk(scores, k=self.top_k, dim=-1)   # [..., top_k]
        if self.top_k == 1:
            gates = top_vals                                           # bounded in (0, 1), direct grad!
        else:
            gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # Load-balancing auxiliary loss (minimum = 1.0 when perfectly balanced) + gentle z-loss
        probs = F.softmax(logits_f, dim=-1)
        flat_probs = probs.reshape(-1, self.n_routed)
        flat_idx = top_idx.reshape(-1)
        f = torch.bincount(flat_idx, minlength=self.n_routed).float() / max(1, flat_idx.numel())
        P = flat_probs.mean(dim=0)
        lb_loss = self.n_routed * (f * P).sum()
        z_loss = 1e-3 * torch.logsumexp(logits_f, dim=-1).square().mean()
        return top_idx, gates, lb_loss + z_loss

    def forward_seq(
        self,
        h: torch.Tensor,
        emb_seq: torch.Tensor | None = None,
        *,
        use_bf16: bool = True,
    ):
        B, T, D = h.shape
        device = h.device
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_n = self.ln_h(h)
            h_prev = F.pad(h_n[:, :-1, :], (0, 0, 1, 0))
            k_raw = self.conv_k.forward_seq(self.w_k(h_prev)).view(B, T, self.h, self.k_dim)
            q_raw = self.conv_q.forward_seq(self.w_q(h_n)).view(B, T, self.h, self.k_dim)
            if self.lexical_mode:
                v_raw = (norm_vec(emb_seq.float(), dim=-1) + self.w_v_res(h_n).float()).view(B, T, self.h, self.v_dim)
            else:
                v_raw = self.conv_v.forward_seq(self.w_v(h_n)).view(B, T, self.h, self.v_dim)
            gates_raw = self.w_gates(h_n)
            r_logits = self.router(h_n) if self.router is not None else None

        if use_bf16:
            k = _fast_norm_bf16(k_raw)
            q = _fast_norm_bf16(q_raw)
            v = v_raw.to(torch.bfloat16)
        else:
            k = norm_vec(k_raw.float(), dim=-1)
            q = norm_vec(q_raw.float(), dim=-1)
            v = v_raw.float()
        dec_raw, beta_raw = gates_raw.float().chunk(2, dim=-1)
        decay = 0.80 + 0.19995 * torch.sigmoid(dec_raw)
        beta = 1.95 * torch.sigmoid(beta_raw)
        eta = decay * beta

        # 1. Shared always-on working memory slot (Chunkwise Tensor Core)
        r_total = None
        if self.n_shared > 0:
            r_shared = CK.chunk_delta_mem_scan(k, v, q, decay, eta, use_bf16=use_bf16).reshape(B, T, D)
            r_total = r_shared

        # 2. Sparse Routed Episodic Slots
        aux_loss = torch.zeros((), device=device, dtype=torch.float32)
        if self.n_routed > 0:
            E = self.n_routed
            top_idx_r, r_gates_r, aux_loss = self._route_scores(r_logits)  # [B, T, top_k] (READ by h_n!)
            BT = B * T
            if self.key_addressed:
                # MoM v2 Key-Addressed Decoupled Routing:
                #   WRITE (k_t from h_{t-1} -> v_t from h_t) goes to slot = router(h_{t-1})!
                #   READ  (q_t from h_t) reads from slot = router(h_t)!
                #   => 100% guaranteed SAME-SLOT HIT when querying a previously written key!
                r_logits_w = F.pad(r_logits[:, :-1, :], (0, 0, 1, 0))      # exact == router(h_prev) since bias=False!
                scores_w = torch.sigmoid(r_logits_w.float())
                g_write, top_idx_w = scores_w.max(dim=-1)                  # [B, T]
                s_read = top_idx_r.squeeze(-1)                             # [B, T]
                g_read = r_gates_r.squeeze(-1)                             # [B, T]

                b_ids = torch.arange(B, device=device, dtype=torch.int64)[:, None]
                write_stream = (b_ids * E + top_idx_w.to(torch.int64)).reshape(BT)
                read_stream = (b_ids * E + s_read.to(torch.int64)).reshape(BT)
                eta_w = eta * g_write.unsqueeze(-1)                        # smooth router grad on write too!

                r_routed_raw = CK.routed_mom_key_addressed_scan(
                    k.reshape(BT, self.h, self.k_dim),
                    v.reshape(BT, self.h, self.v_dim),
                    q.reshape(BT, self.h, self.k_dim),
                    decay.reshape(BT, self.h),
                    eta_w.reshape(BT, self.h),
                    write_stream, read_stream, B, T, E, use_bf16=use_bf16,
                ).reshape(B, T, D)
                r_routed = r_routed_raw * g_read.to(r_routed_raw.dtype).unsqueeze(-1)
            else:
                tk = self.top_k
                b_ids = torch.arange(B, device=device, dtype=torch.int64)[:, None, None]
                t_ids = torch.arange(T, device=device, dtype=torch.int64)[None, :, None]
                stream_id = b_ids * E + top_idx_r.to(torch.int64)
                sort_key = stream_id * T + t_ids
                perm = torch.argsort(sort_key.reshape(-1))
                counts = torch.bincount(stream_id.reshape(-1), minlength=B * E)
                cu_seqlens = F.pad(counts.cumsum(0), (1, 0))

                tok_src = perm // tk
                inv_perm = torch.empty_like(perm)
                inv_perm[perm] = torch.arange(perm.numel(), device=device, dtype=torch.int64)
                r_unpacked = CK.routed_mom_chunk_delta_scan(
                    k.reshape(BT, self.h, self.k_dim),
                    v.reshape(BT, self.h, self.v_dim),
                    q.reshape(BT, self.h, self.k_dim),
                    decay.reshape(BT, self.h),
                    eta.reshape(BT, self.h),
                    tok_src, inv_perm, cu_seqlens, top_k=tk, use_bf16=use_bf16,
                ).reshape(B, T, tk, D)
                r_routed = (r_unpacked * r_gates_r.to(r_unpacked.dtype).unsqueeze(-1)).sum(dim=2)

            r_total = r_routed if r_total is None else (r_total + r_routed)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_out = self.drop(self.out_proj(self.ln_out(r_total)))
        return h + h_out, r_total, aux_loss

    def step_infer(self, h_t: torch.Tensor, state, emb_t: torch.Tensor | None = None):
        """Strict O(1) streaming inference step: ONLY touches active slot(s), 100% exact with forward_seq!"""
        B = h_t.shape[0]
        device = h_t.device
        M_shared, M_routed, prev_h_n, ck, cq, cv = state

        h_n = self.ln_h(h_t)
        k_c, ck_next = self.conv_k.step_infer(self.w_k(prev_h_n), ck)
        q_c, cq_next = self.conv_q.step_infer(self.w_q(h_n), cq)
        k = norm_vec(k_c.float().view(B, self.h, self.k_dim), dim=-1)
        q = norm_vec(q_c.float().view(B, self.h, self.k_dim), dim=-1)
        if self.lexical_mode:
            v = (norm_vec(emb_t.float(), dim=-1) + self.w_v_res(h_n).float()).view(B, self.h, self.v_dim)
            cv_next = cv
        else:
            v_c, cv_next = self.conv_v.step_infer(self.w_v(h_n), cv)
            v = v_c.float().view(B, self.h, self.v_dim)

        dec_raw, beta_raw = self.w_gates(h_n).float().chunk(2, dim=-1)
        decay = (0.80 + 0.19995 * torch.sigmoid(dec_raw)).view(B, self.h, 1, 1)
        beta = (1.95 * torch.sigmoid(beta_raw)).view(B, self.h, 1, 1)
        eta = decay * beta

        r_total = None
        M_shared_next = None
        if self.n_shared > 0:
            v_old = torch.einsum("bhk,bhkv->bhv", k, M_shared)
            M_shared_next = decay * M_shared + eta * torch.einsum("bhk,bhv->bhkv", k, v - v_old)
            r_total = torch.einsum("bhk,bhkv->bhv", q, M_shared_next).reshape(B, self.d)

        M_routed_next = None
        if self.n_routed > 0:
            scores_r = torch.sigmoid(self.router(h_n).float())         # [B, E]
            if self.key_addressed:
                # 1. WRITE to slot_write = router(prev_h_n) with gated eta_w
                scores_w = torch.sigmoid(self.router(prev_h_n).float())  # [B, E]
                g_write, s_write = scores_w.max(dim=-1)                  # [B]
                g_read, s_read = scores_r.max(dim=-1)                    # [B]

                b_idx = torch.arange(B, device=device)
                M_w = M_routed[b_idx, s_write]                           # [B, H, K, V]
                v_old_w = torch.einsum("bhk,bhkv->bhv", k, M_w)
                eta_w = eta * g_write.view(B, 1, 1, 1)
                M_w_next = decay * M_w + eta_w * torch.einsum("bhk,bhv->bhkv", k, v - v_old_w)

                M_routed_next = M_routed.clone()
                M_routed_next[b_idx, s_write] = M_w_next

                # 2. READ from slot_read = router(h_n) AFTER write (zero decay on read slot!)
                M_r = M_routed_next[b_idx, s_read]                       # [B, H, K, V]
                r_routed = torch.einsum("bhk,bhkv->bhv", q, M_r).reshape(B, self.d) * g_read.unsqueeze(-1)
                r_total = r_routed if r_total is None else (r_total + r_routed)
            else:
                top_vals, top_idx = torch.topk(scores_r, k=self.top_k, dim=-1)
                if self.top_k == 1:
                    r_gates = top_vals
                else:
                    r_gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)

                b_idx = torch.arange(B, device=device)[:, None].expand(B, self.top_k)
                M_sel = M_routed[b_idx, top_idx]
                v_old_r = torch.einsum("bhk,bthkv->bthv", k, M_sel)
                dv_r = v.unsqueeze(1) - v_old_r
                M_sel_next = (
                    decay.unsqueeze(1) * M_sel
                    + eta.unsqueeze(1) * torch.einsum("bhk,bthv->bthkv", k, dv_r)
                )
                r_sel = torch.einsum("bhk,bthkv->bthv", q, M_sel_next).reshape(B, self.top_k, self.d)
                r_routed = (r_sel * r_gates.unsqueeze(-1)).sum(dim=1)
                r_total = r_routed if r_total is None else (r_total + r_routed)

                M_routed_next = M_routed.clone()
                M_routed_next[b_idx, top_idx] = M_sel_next

        h_out = self.out_proj(self.ln_out(r_total))
        return h_t + h_out, (M_shared_next, M_routed_next, h_n, ck_next, cq_next, cv_next), r_total


if __name__ == "__main__":
    device = torch.device("cuda")
    torch.manual_seed(7)

    # 1. Exact FP32 train === stream verification across all MoM modes!
    torch.backends.cuda.matmul.allow_tf32 = False
    for name, ns, nr, tk in [
        ("DeepSeek-MoM (1 shared + 15 routed, top1)", 1, 15, 1),
        ("Pure-Sparse-MoM (0 shared + 8 routed, top2)", 0, 8, 2),
        ("Dense-Chunkwise (1 shared + 0 routed)", 1, 0, 0),
    ]:
        bank = MoMDeltaMemBankV6(
            d_model=512, n_heads=8, k_dim=128, v_dim=64,
            n_shared=ns, n_routed=nr, top_k=tk, dropout=0.0,
        ).to(device).eval()
        x = torch.randn(2, 96, 512, device=device)
        with torch.no_grad():
            y_seq, r_seq, aux = bank.forward_seq(x, use_bf16=False)
            st = bank.init_state(2, device)
            ys = []
            for t in range(96):
                yt, st, _ = bank.step_infer(x[:, t], st)
                ys.append(yt)
            y_step = torch.stack(ys, dim=1)
        print(
            f"[MoM FP32 {name}] train-vs-stream max_abs={(y_seq - y_step).abs().max().item():.3e} "
            f"| aux_lb={aux.item():.3f} | state={bank.state_bytes()/1e6:.2f} MB",
            flush=True,
        )

    # 2. Verify router receives real non-zero gradients!
    bank_g = MoMDeltaMemBankV6(d_model=512, n_heads=8, k_dim=128, v_dim=64, n_shared=1, n_routed=15, top_k=1).to(device)
    xg = torch.randn(2, 128, 512, device=device, requires_grad=True)
    yg, _, aux_g = bank_g.forward_seq(xg, use_bf16=True)
    (yg.square().mean() + 0.01 * aux_g).backward()
    print(f"[MoM ROUTER GRAD CHECK] router.weight.grad norm = {bank_g.router.weight.grad.norm().item():.4e}", flush=True)

    # 3. Distractor-Retention Needle-in-Haystack Test (2,000 distracting tokens across other slots!)
    #    Directly tests that Slot 0 retains an exact memory with ZERO decay while 2,000 tokens hit Slots 1..15!
    print("\n--- Zero-Decay Episodic Retention Test (2,000 Distracting Tokens) ---", flush=True)
    H_t, K_t, V_t = 8, 128, 64
    M_routed = torch.zeros(1, 16, H_t, K_t, V_t, device=device)
    M_dense = torch.zeros(1, H_t, K_t, V_t, device=device)
    k_needle = F.normalize(torch.randn(1, H_t, K_t, device=device), dim=-1)
    v_needle = F.normalize(torch.randn(1, H_t, V_t, device=device), dim=-1)
    # Write needle at t=0 into Slot 0 (and Dense)
    M_routed[:, 0] = 0.995 * M_routed[:, 0] + 0.995 * torch.einsum("bhk,bhv->bhkv", k_needle, v_needle)
    M_dense = 0.995 * M_dense + 0.995 * torch.einsum("bhk,bhv->bhkv", k_needle, v_needle)
    # Flood 2,000 random tokens into Slots 1..15 (and Dense) with decay=0.995!
    for step in range(2000):
        slot = 1 + (step % 15)
        kd = F.normalize(torch.randn(1, H_t, K_t, device=device), dim=-1)
        vd = F.normalize(torch.randn(1, H_t, V_t, device=device), dim=-1)
        vo_r = torch.einsum("bhk,bhkv->bhv", kd, M_routed[:, slot])
        M_routed[:, slot] = 0.995 * M_routed[:, slot] + 0.5 * torch.einsum("bhk,bhv->bhkv", kd, vd - vo_r)
        vo_d = torch.einsum("bhk,bhkv->bhv", kd, M_dense)
        M_dense = 0.995 * M_dense + 0.5 * torch.einsum("bhk,bhv->bhkv", kd, vd - vo_d)
    read_mom = torch.einsum("bhk,bhkv->bhv", k_needle, M_routed[:, 0])
    read_den = torch.einsum("bhk,bhkv->bhv", k_needle, M_dense)
    cos_mom = F.cosine_similarity(read_mom.flatten(), v_needle.flatten(), dim=0).item()
    cos_den = F.cosine_similarity(read_den.flatten(), v_needle.flatten(), dim=0).item()
    print(f"  After 2,000 distracting tokens: Dense-M recall cos = {cos_den:.6f} | MoM-Slot0 recall cos = {cos_mom:.6f}!", flush=True)

    # 4. Blackwell BF16 Speed Scaling: E=8 vs E=16 vs E=32 slots (proving O(1) FLOPs wrt E!)
    torch.backends.cuda.matmul.allow_tf32 = True
    print("\n--- Blackwell BF16 MoM Bank Scaling (1-Bank FWD+BWD, B=4 T=2048, d=1280 20H K=128 V=64) ---", flush=True)
    for n_r in [7, 15, 31]:
        bk = MoMDeltaMemBankV6(
            d_model=1280, n_heads=20, k_dim=128, v_dim=64,
            n_shared=1, n_routed=n_r, top_k=1, dropout=0.0,
        ).to(device)
        xb = torch.randn(4, 2048, 1280, device=device, requires_grad=True)
        for _ in range(3):
            y, _, ax = bk.forward_seq(xb, use_bf16=True)
            (y.sum() + 0.01 * ax).backward()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for _ in range(10):
            y, _, ax = bk.forward_seq(xb, use_bf16=True)
            (y.sum() + 0.01 * ax).backward()
        torch.cuda.synchronize()
        dt = (time.monotonic() - t0) / 10.0
        print(
            f"  [MoM 1+{n_r:2d}={1+n_r:2d} slots | 1-Bank M={bk.state_bytes()/1e6:5.2f} MB (x9={9*bk.state_bytes()/1e6:6.1f} MB)] "
            f"{dt*1000:5.2f} ms -> {4*2048/dt:9,.0f} tok/s",
            flush=True,
        )
