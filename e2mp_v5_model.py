"""E2-MP Spiking v5 (~335M–358M Pure Hard-Spiking Neuromorphic LM, O(1) Streaming):
- 14 layers x d=1280: 40 cortical columns x 32 hard 0/1 ALIF neurons (17,920 spiking neurons) + 14x SwiGLU(1280->3584)
- 4-Bank Multi-Timescale Delta-Rule Hebbian Fast-Weight Memory at L3, L6, L9, L12:
  * H=20 heads, K=64 (or K=32), V=64 -> up to 327,680 live fast synapses (~1.31 MB O(1) state!)
  * Per-head multi-timescale decay initialization [0.82 .. 0.9998] for rock-solid multi-turn 2048-tok retention & overwrite
  * Bank 3 (L12) lexical mode + z_copy direct vocabulary copy gate
- Exact causal global topic field M_topic injected into L4, L7, L10, L13
"""
import math, time
import torch
from torch import nn
from torch.nn import functional as F

import e2mp_v5_kernels as K5
from e2mp_v4_model import norm_vec, SwiGLUV4, ALIFColumnLayerV4


class DeltaHebbianMemBankV5(nn.Module):
    """Multi-head Delta-Rule Fast-Weight Memory with per-head multi-timescale decay init [0.82, 0.9998]."""
    def __init__(
        self,
        d_model=1280,
        n_heads=20,
        k_dim=64,
        v_dim=64,
        decay_lo=1.5,
        decay_hi=5.2,
        lexical_mode=False,
        res_scale=1.0,
        dropout=0.05,
        chk=8,
    ):
        super().__init__()
        assert n_heads * v_dim == d_model and k_dim in (32, 64) and v_dim == 64
        self.d = d_model
        self.h = n_heads
        self.k_dim = k_dim
        self.v_dim = v_dim
        self.lexical_mode = lexical_mode
        self.chk = chk

        self.ln_h = nn.LayerNorm(d_model)
        self.w_k = nn.Linear(d_model, n_heads * k_dim, bias=False)
        self.w_q = nn.Linear(d_model, n_heads * k_dim, bias=False)
        if not lexical_mode:
            self.w_v = nn.Linear(d_model, d_model, bias=False)
        else:
            self.w_v_res = nn.Linear(d_model, d_model, bias=False)
            nn.init.normal_(self.w_v_res.weight, std=0.01)

        self.w_gates = nn.Linear(d_model, 2 * n_heads)
        nn.init.normal_(self.w_gates.weight, std=0.01)
        with torch.no_grad():
            # Multi-scale per-head decay bias: fast heads (sentence) -> slow heads (2048-tok multi-turn profile!)
            self.w_gates.bias[:n_heads].copy_(torch.linspace(decay_lo, decay_hi, n_heads))
            self.w_gates.bias[n_heads:].fill_(-1.0)

        self.ln_out = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 * res_scale)
        self.drop = nn.Dropout(dropout)

    def init_state(self, b, device):
        return (
            torch.zeros(b, self.h, self.k_dim, self.v_dim, device=device, dtype=torch.float32),
            torch.zeros(b, self.d, device=device, dtype=torch.float32),
        )

    def forward_seq(self, h, emb_seq=None, *, use_bf16=True):
        B, T, D = h.shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_n = self.ln_h(h)
            h_prev = F.pad(h_n[:, :-1, :], (0, 0, 1, 0))
            k_raw = self.w_k(h_prev).view(B, T, self.h, self.k_dim)
            q_raw = self.w_q(h_n).view(B, T, self.h, self.k_dim)
            if self.lexical_mode:
                v_raw = (norm_vec(emb_seq.float(), dim=-1) + self.w_v_res(h_n).float()).view(B, T, self.h, self.v_dim)
            else:
                v_raw = self.w_v(h_n).view(B, T, self.h, self.v_dim)
            gates = self.w_gates(h_n)

        k = norm_vec(k_raw.float(), dim=-1)
        q = norm_vec(q_raw.float(), dim=-1)
        v = v_raw.float()
        dec_raw, eta_raw = gates.float().chunk(2, dim=-1)
        # Extended slow-tail upper bound 0.9998 (half-life up to ~3,500 tokens for multi-turn profiles!)
        decay = 0.82 + 0.1798 * torch.sigmoid(dec_raw)
        eta = 0.95 * torch.sigmoid(eta_raw)

        r = K5.triton_delta_mem_scan(k, v, q, decay, eta, chk=self.chk).reshape(B, T, D)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_out = self.drop(self.out_proj(self.ln_out(r)))
        return h + h_out, r

    def step_infer(self, h_t, state, emb_t=None):
        B = h_t.shape[0]
        M, prev_h_n = state
        h_n = self.ln_h(h_t)
        k = norm_vec(self.w_k(prev_h_n).float().view(B, self.h, self.k_dim), dim=-1)
        q = norm_vec(self.w_q(h_n).float().view(B, self.h, self.k_dim), dim=-1)
        if self.lexical_mode:
            v = (norm_vec(emb_t.float(), dim=-1) + self.w_v_res(h_n).float()).view(B, self.h, self.v_dim)
        else:
            v = self.w_v(h_n).float().view(B, self.h, self.v_dim)
        dec_raw, eta_raw = self.w_gates(h_n).float().chunk(2, dim=-1)
        decay = (0.82 + 0.1798 * torch.sigmoid(dec_raw)).view(B, self.h, 1, 1)
        eta = (0.95 * torch.sigmoid(eta_raw)).view(B, self.h, 1, 1)

        v_old = torch.einsum("bhk,bhkv->bhv", k, M)
        M_next = decay * M + eta * torch.einsum("bhk,bhv->bhkv", k, v - v_old)
        r = torch.einsum("bhk,bhkv->bhv", q, M_next).reshape(B, self.d)
        h_out = self.out_proj(self.ln_out(r))
        return h_t + h_out, (M_next, h_n), r


class E2MPSpikingV5(nn.Module):
    """~335M Pure Hard-Spiking Neuromorphic LM:
    14x1280 ALIF (40 cols x 32) + 14xSwiGLU(3584) + 4-Bank Delta-Rule M (H=20, K=64, V=64) + M_topic + z_copy.
    """
    def __init__(
        self,
        vocab=49152,
        d_model=1280,
        d_ffn=3584,
        n_layers=14,
        n_heads=20,
        k_dim=64,
        v_dim=64,
        dropout=0.05,
        chk=8,
    ):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.k_dim = k_dim
        self.v_dim = v_dim
        res_scale = 1.0 / math.sqrt(2.0 * n_layers)

        self.emb = nn.Embedding(vocab, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.emb_drop = nn.Dropout(dropout)

        # Smooth 14-layer cortical timescale hierarchy (fast local syntax -> slow discourse)
        self.alifs = nn.ModuleList([
            ALIFColumnLayerV4(
                d_model,
                32,
                decay_lo=-0.8 + 4.4 * (l / max(1, n_layers - 1)),
                decay_hi=1.2 + 4.6 * (l / max(1, n_layers - 1)),
                res_scale=res_scale,
                dropout=dropout,
            )
            for l in range(n_layers)
        ])
        self.ffns = nn.ModuleList([
            SwiGLUV4(d_model, d_ffn, dropout=dropout, res_scale=res_scale)
            for _ in range(n_layers)
        ])

        # 4-Bank Multi-Timescale Delta-Rule Fast-Weight Memory at L3, L6, L9, L12
        self.mem_layers = {3: 0, 6: 1, 9: 2, 12: 3}
        self.mems = nn.ModuleList([
            DeltaHebbianMemBankV5(d_model, n_heads, k_dim, v_dim, decay_lo=1.0, decay_hi=3.5, lexical_mode=False, res_scale=res_scale, dropout=dropout, chk=chk),
            DeltaHebbianMemBankV5(d_model, n_heads, k_dim, v_dim, decay_lo=1.8, decay_hi=4.5, lexical_mode=False, res_scale=res_scale, dropout=dropout, chk=chk),
            DeltaHebbianMemBankV5(d_model, n_heads, k_dim, v_dim, decay_lo=2.4, decay_hi=5.2, lexical_mode=False, res_scale=res_scale, dropout=dropout, chk=chk),
            DeltaHebbianMemBankV5(d_model, n_heads, k_dim, v_dim, decay_lo=2.8, decay_hi=5.6, lexical_mode=True,  res_scale=res_scale, dropout=dropout, chk=chk),
        ])

        # Persistent Global Salience Topic Anchor M_topic injected into L4, L7, L10, L13
        self.topic_sal = nn.Linear(d_model, 1)
        nn.init.zeros_(self.topic_sal.bias)
        self.topic_inject = nn.ModuleDict({
            "4":  nn.Linear(d_model, d_model, bias=False),
            "7":  nn.Linear(d_model, d_model, bias=False),
            "10": nn.Linear(d_model, d_model, bias=False),
            "13": nn.Linear(d_model, d_model, bias=False),
        })
        for m in self.topic_inject.values():
            nn.init.normal_(m.weight, std=0.01)

        # Direct anti-ghost lexical copy gate from Bank 3 (L12, lexical_mode=True)
        self.copy_gate_net = nn.Sequential(nn.Linear(d_model + 1, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.normal_(self.copy_gate_net[-1].weight, std=1e-2)
        nn.init.constant_(self.copy_gate_net[-1].bias, -2.5)
        self.copy_scale = nn.Parameter(torch.tensor(8.0))

        self.final_ln = nn.LayerNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(vocab))

    def cfg_dict(self):
        return {
            "vocab": self.vocab, "d_model": self.d_model, "d_ffn": self.d_ffn,
            "n_layers": self.n_layers, "n_heads": self.n_heads,
            "k_dim": self.k_dim, "v_dim": self.v_dim,
        }

    def init_state(self, b, device):
        alif_sts = [alif.init_state(b, device) for alif in self.alifs]
        mem_sts = [mem.init_state(b, device) for mem in self.mems]
        t_num = torch.zeros(b, self.d_model, device=device, dtype=torch.float32)
        t_den = torch.zeros(b, 1, device=device, dtype=torch.float32)
        return (alif_sts, mem_sts, t_num, t_den)

    def forward_seq(self, x_seq, *, use_bf16=True, return_aux=False):
        B, T = x_seq.shape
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
        r_lex = None
        for l in range(self.n_layers):
            extra = None
            if str(l) in self.topic_inject:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    extra = self.topic_inject[str(l)](topic_prev)
            h, sr = self.alifs[l].forward_seq(h, extra_drive=extra, use_bf16=use_bf16)
            srs.append(sr)
            if l in self.mem_layers:
                bi = self.mem_layers[l]
                h, r_m = self.mems[bi].forward_seq(h, emb_seq=emb_seq if bi == 3 else None, use_bf16=use_bf16)
                if bi == 3:
                    r_lex = r_m
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h = self.ffns[l](h)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_fin = self.final_ln(h)
            z_main = F.linear(h_fin, self.emb.weight, self.out_bias)
            r_norm_val = r_lex.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(h_fin.dtype)
            g_copy = F.softplus(self.copy_scale).to(h_fin.dtype) * torch.sigmoid(
                self.copy_gate_net(torch.cat((h_fin, r_norm_val), dim=-1))
            )
            emb_norm = norm_vec(self.emb.weight.float(), dim=-1).to(h_fin.dtype)
            z_copy = g_copy * F.linear(norm_vec(r_lex.to(h_fin.dtype), dim=-1), emb_norm)
            logits = (z_main + z_copy).float().reshape(B * T, self.vocab)

        if return_aux:
            return logits, srs
        return logits

    def step_infer(self, full_st, tok, *, aux=False):
        alif_sts, mem_sts, t_num, t_den = full_st
        emb_t = self.emb(tok).float()
        h = emb_t
        sal = torch.sigmoid(self.topic_sal(emb_t))
        topic_prev = t_num / t_den.clamp_min(1e-4)
        t_num_next = t_num + sal * emb_t
        t_den_next = t_den + sal

        new_alif_sts = []
        new_mem_sts = list(mem_sts)
        srs = []
        r_lex = None
        for l in range(self.n_layers):
            extra = self.topic_inject[str(l)](topic_prev) if str(l) in self.topic_inject else None
            h, ast, sr = self.alifs[l].step_infer(h, alif_sts[l], extra_drive=extra)
            new_alif_sts.append(ast)
            if aux:
                srs.append(sr.detach())
            if l in self.mem_layers:
                bi = self.mem_layers[l]
                h, mst, r_m = self.mems[bi].step_infer(h, mem_sts[bi], emb_t=emb_t if bi == 3 else None)
                new_mem_sts[bi] = mst
                if bi == 3:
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
        return (new_alif_sts, new_mem_sts, t_num_next, t_den_next), logits, (srs if aux else None)


if __name__ == "__main__":
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(7)

    model = E2MPSpikingV5(dropout=0.0).to(device)
    model.eval()
    n_tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_emb = model.emb.weight.numel()
    print(f"V5 PARAMS: total={n_tot:,} (tied_emb={n_emb:,}, pure_backbone+4M={n_tot - n_emb:,})", flush=True)

    # 1. Strict FP32 train vs streaming equivalence test
    B, T_eq = 2, 32
    x = torch.randint(0, 49152, (B, T_eq), device=device)
    with torch.no_grad():
        logits_seq = model.forward_seq(x, use_bf16=False).view(B, T_eq, -1)
        st = model.init_state(B, device)
        outs = []
        for t in range(T_eq):
            st, lg, _ = model.step_infer(st, x[:, t])
            outs.append(lg)
        logits_step = torch.stack(outs, dim=1)
    print("V5 FP32 TRAIN-vs-STREAM MAX ABS:", float((logits_seq - logits_step).abs().max()), flush=True)

    # 2. Real GB10 BF16+TF32 training throughput benchmark (K=64 vs K=32, T=1024 vs T=2048)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for k_dim, bs, seq_len, chk in [(64, 16, 1024, 8), (64, 8, 2048, 16), (32, 16, 1024, 8), (32, 8, 2048, 16)]:
        m = E2MPSpikingV5(k_dim=k_dim, dropout=0.05, chk=chk).to(device)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        xb = torch.randint(0, 49152, (bs, seq_len), device=device)
        yb = torch.randint(0, 49152, (bs, seq_len), device=device)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            lg, srs = m.forward_seq(xb, use_bf16=True, return_aux=True)
            loss = F.cross_entropy(lg, yb.reshape(-1)) + 0.1 * sum((sr - 0.145).square() for sr in srs)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            lg, srs = m.forward_seq(xb, use_bf16=True, return_aux=True)
            loss = F.cross_entropy(lg, yb.reshape(-1)) + 0.1 * sum((sr - 0.145).square() for sr in srs)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = (time.monotonic() - t0) / 5.0
        mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"V5 BENCH (K={k_dim}, BS={bs}, T={seq_len}, chk={chk}): {dt:.3f}s/step | {bs*seq_len/dt:,.0f} tok/s | peak_mem={mem_gb:.1f} GB", flush=True)
        del m, opt
        torch.cuda.empty_cache()
