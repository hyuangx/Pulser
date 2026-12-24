"""E2-MP Spiking v4 — Mature Neuromorphic Architecture (~153M Params, ZERO Python Time Loops!).

Key breakthroughs over Spiking v3:
  1. Whole-sequence fused Triton ALIF cortical-column scan (32 columns x 32 hard 0/1 neurons = 1,024/layer,
     2 biological microsteps/tok, 32x32 local recurrent synapses in SRAM, ZERO Python loops, 860k tok/s/layer).
  2. Multi-bank Delta-Rule Hebbian Fast-Weight Synaptic Memory (3 banks x 16 heads x 32x64 = 98,304 fast
     error-correcting synapses, 100% O(1) streaming memory, fused whole-sequence Triton scan at 800k tok/s):
       - Bank 0 (Layer 2): fast-medium clause/paragraph binding
       - Bank 1 (Layer 4): slow cross-paragraph relational Entity x Attribute -> Value binding
       - Bank 2 (Layer 6): persistent lexical emb-space binding + anti-ghost direct vocab copy z_copy
  3. Persistent Global Salience Topic Anchor M_topic (causal cumsum in O(1) streaming state) injected into
     deep cortical layers (Layers 3, 5, 7).
  4. Deep 8-layer Pre-Norm multi-timescale hard 0/1 ALIF + SwiGLU (1024 -> 2816 -> 1024) + weight-tied 1024d emb.
"""
import math, time
import torch
from torch import nn
from torch.nn import functional as F

import e2mp_v4_kernels as K


def norm_vec(x, dim=-1):
    return x / x.square().sum(dim=dim, keepdim=True).add(1e-6).sqrt()


class SwiGLUV4(nn.Module):
    def __init__(self, d_model, d_ffn, dropout=0.05, res_scale=1.0):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ffn, bias=False)
        self.w3 = nn.Linear(d_ffn, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.w12.weight, std=0.02)
        nn.init.normal_(self.w3.weight, std=0.02 * res_scale)

    def forward(self, x):
        h = self.ln(x)
        a, b = self.w12(h).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(a) * b))


class ALIFColumnLayerV4(nn.Module):
    """Cortical-column hard 0/1 ALIF layer: G=32 columns x C=32 neurons = 1,024 neurons.
    Whole-sequence fused Triton scan in training, exact O(1) single-step in streaming inference."""
    def __init__(self, d_model=1024, col_size=32, decay_lo=-0.5, decay_hi=3.0, res_scale=1.0, dropout=0.05):
        super().__init__()
        assert d_model % col_size == 0 and col_size == 32
        self.d = d_model
        self.c = col_size
        self.g = d_model // col_size

        self.ln_in = nn.LayerNorm(d_model)
        self.w_in = nn.Linear(d_model, d_model, bias=True)
        nn.init.normal_(self.w_in.weight, std=0.02)
        nn.init.zeros_(self.w_in.bias)

        # Per-column local recurrent synapses W_loc[G, 32, 32]
        self.w_loc = nn.Parameter(torch.randn(self.g, col_size, col_size) * 0.04)
        self.decay_logit = nn.Parameter(torch.linspace(decay_lo, decay_hi, d_model))
        self.adapt_decay_logit = nn.Parameter(torch.full((d_model,), 2.2))
        self.adapt_beta = nn.Parameter(torch.full((d_model,), -1.0))
        self.theta_base = nn.Parameter(torch.full((d_model,), -1.2))

        self.ln_out = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 * res_scale)
        self.drop = nn.Dropout(dropout)

    def init_state(self, b, device):
        z = torch.zeros(b, self.g, self.c, device=device, dtype=torch.float32)
        return (z, z.clone(), z.clone())

    def _params_once(self):
        lam_v = torch.sigmoid(self.decay_logit.float())
        scale_v = (1.0 - lam_v).sqrt()
        lam_a = torch.sigmoid(self.adapt_decay_logit.float())
        beta_a = F.softplus(self.adapt_beta.float())
        theta0 = F.softplus(self.theta_base.float())
        return lam_v, scale_v, lam_a, beta_a, theta0

    def forward_seq(self, x, extra_drive=None, *, use_bf16=True):
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            raw = self.w_in(self.ln_in(x))
            if extra_drive is not None:
                raw = raw + extra_drive
        inp = F.layer_norm(raw.float(), (self.d,))
        lam_v, scale_v, lam_a, beta_a, theta0 = self._params_once()
        out_raw, sr_seq = K.triton_alif_col_scan(inp, self.w_loc, lam_v, scale_v, lam_a, beta_a, theta0, 10.0)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            h_out = self.drop(self.out_proj(self.ln_out(out_raw)))
        return x + h_out, sr_seq.mean()

    def step_infer(self, x_t, state, extra_drive=None):
        # x_t: [B, D]
        B = x_t.shape[0]
        vn, sn, an = state
        raw = self.w_in(self.ln_in(x_t))
        if extra_drive is not None:
            raw = raw + extra_drive
        inp = F.layer_norm(raw.float(), (self.d,)).view(B, self.g, self.c)
        lam_v, scale_v, lam_a, beta_a, theta0 = self._params_once()
        lv = lam_v.view(1, self.g, self.c)
        sv = scale_v.view(1, self.g, self.c)
        la = lam_a.view(1, self.g, self.c)
        ba = beta_a.view(1, self.g, self.c)
        t0 = theta0.view(1, self.g, self.c)
        w = self.w_loc.float()

        # Microstep 0
        lat0 = torch.einsum('bgj,gji->bgi', sn, w)
        vp0 = lv * vn + sv * inp + lat0
        th0 = t0 + ba * an
        sn0 = (vp0 - th0 >= 0.0).float()
        vn0 = vp0 - th0 * sn0
        an0 = la * an + (1.0 - la) * sn0

        # Microstep 1
        lat1 = torch.einsum('bgj,gji->bgi', sn0, w)
        vp1 = lv * vn0 + lat1
        th1 = t0 + ba * an0
        sn1 = (vp1 - th1 >= 0.0).float()
        vn = vp1 - th1 * sn1
        an = la * an0 + (1.0 - la) * sn1

        sr = 0.5 * (sn0 + sn1)
        out_raw = (torch.tanh(vn) + sr).view(B, self.d)
        h_out = self.out_proj(self.ln_out(out_raw))
        return x_t + h_out, (vn, sn1, an), sr.mean()


class DeltaHebbianMemBankV4(nn.Module):
    """Multi-head Delta-Rule Hebbian Fast-Weight Synaptic Memory (H=16, K=32, V=64 -> 1024d).
    Write key k_t comes from h_{t-1} (preceding subject/relation context) to bind current value v_t!
    Whole-sequence fused Triton scan in training, exact O(1) matvec in streaming inference."""
    def __init__(self, d_model=1024, n_heads=16, k_dim=32, v_dim=64, decay_bias=3.5, lexical_mode=False, res_scale=1.0, dropout=0.05):
        super().__init__()
        assert n_heads * v_dim == d_model and k_dim == 32 and v_dim == 64
        self.d = d_model
        self.h = n_heads
        self.k_dim = k_dim
        self.v_dim = v_dim
        self.lexical_mode = lexical_mode

        self.ln_h = nn.LayerNorm(d_model)
        self.w_k = nn.Linear(d_model, n_heads * k_dim, bias=False)
        self.w_q = nn.Linear(d_model, n_heads * k_dim, bias=False)
        if not lexical_mode:
            self.w_v = nn.Linear(d_model, n_heads * v_dim, bias=False)
        else:
            # Lexical bank stores exact normalized emb(tok_t) + small residual!
            self.w_v_res = nn.Linear(d_model, d_model, bias=False)
            nn.init.normal_(self.w_v_res.weight, std=0.005)

        self.w_gates = nn.Linear(d_model, 2 * n_heads, bias=True)
        nn.init.zeros_(self.w_gates.weight)
        with torch.no_grad():
            self.w_gates.bias[:n_heads].fill_(decay_bias)  # high retention (0.95..0.995)
            self.w_gates.bias[n_heads:].fill_(-1.0)        # selective write rate eta ~ 0.27

        self.ln_out = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 * res_scale)
        self.drop = nn.Dropout(dropout)

    def init_state(self, b, device):
        return (
            torch.zeros(b, self.h, self.k_dim, self.v_dim, device=device, dtype=torch.float32),
            torch.zeros(b, self.d, device=device, dtype=torch.float32),  # prev_h_norm
        )

    def forward_seq(self, h, emb_seq=None, *, use_bf16=True):
        B, T, D = h.shape
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            h_n = self.ln_h(h)
            h_prev = F.pad(h_n[:, :-1, :], (0, 0, 1, 0))
            k_raw = self.w_k(h_prev).view(B, T, self.h, self.k_dim)
            q_raw = self.w_q(h_n).view(B, T, self.h, self.k_dim)
            if self.lexical_mode:
                v_raw = (norm_vec(emb_seq.float(), dim=-1) + self.w_v_res(h_n).float()).view(B, T, self.h, self.v_dim)
            else:
                v_raw = self.w_v(h_n).view(B, T, self.h, self.v_dim)
            gates = self.w_gates(h_n)  # [B, T, 2*H]

        k = norm_vec(k_raw.float(), dim=-1)
        q = norm_vec(q_raw.float(), dim=-1)
        v = v_raw.float()
        dec_raw, eta_raw = gates.float().chunk(2, dim=-1)
        # Keep decay strictly in [0.85, 0.9995] and eta in (0, 0.95) for rock-solid Delta-Rule stability
        decay = 0.85 + 0.1495 * torch.sigmoid(dec_raw)
        eta = 0.95 * torch.sigmoid(eta_raw)

        r = K.triton_delta_mem_scan(k, v, q, decay, eta).reshape(B, T, D)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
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
        decay = (0.85 + 0.1495 * torch.sigmoid(dec_raw)).view(B, self.h, 1, 1)
        eta = (0.95 * torch.sigmoid(eta_raw)).view(B, self.h, 1, 1)

        v_old = torch.einsum('bhk,bhkv->bhv', k, M)
        M_next = decay * M + eta * torch.einsum('bhk,bhv->bhkv', k, v - v_old)
        r = torch.einsum('bhk,bhkv->bhv', q, M_next).reshape(B, self.d)
        h_out = self.out_proj(self.ln_out(r))
        return h_t + h_out, (M_next, h_n), r


class E2MPSpikingV4(nn.Module):
    """~153M Pure Hard-Spiking Neuromorphic LM: 8x1024 ALIF + 8xSwiGLU + 3-Bank Delta-Rule M + M_topic + z_copy."""
    def __init__(self, vocab=49152, d_model=1024, d_ffn=2816, n_layers=8, dropout=0.06):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.n_layers = n_layers
        res_scale = 1.0 / math.sqrt(2.0 * n_layers)

        # Weight-tied trainable 1024-d lexical space
        self.emb = nn.Embedding(vocab, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.emb_drop = nn.Dropout(dropout)

        # 8-layer timescale hierarchy (fast -> medium -> slow -> very-slow)
        decay_ranges = [
            (-0.8, 1.2), (0.2, 2.0),   # L0, L1: fast lexical/syntactic
            (1.0, 2.8),  (1.6, 3.4),   # L2, L3: medium clause/subject
            (2.2, 4.0),  (2.6, 4.5),   # L4, L5: slow entity/relational
            (3.0, 5.0),  (3.4, 5.5),   # L6, L7: very-slow discourse
        ]
        self.alifs = nn.ModuleList([
            ALIFColumnLayerV4(d_model, 32, lo, hi, res_scale=res_scale, dropout=dropout)
            for lo, hi in decay_ranges[:n_layers]
        ])
        self.ffns = nn.ModuleList([
            SwiGLUV4(d_model, d_ffn, dropout=dropout, res_scale=res_scale)
            for _ in range(n_layers)
        ])

        # 3-Bank Multi-Timescale Delta-Rule Hebbian Fast-Weight Memory at layers 2, 4, 6
        self.mem_layers = {2: 0, 4: 1, 6: 2}
        self.mems = nn.ModuleList([
            DeltaHebbianMemBankV4(d_model, 16, 32, 64, decay_bias=2.2, lexical_mode=False, res_scale=res_scale, dropout=dropout),
            DeltaHebbianMemBankV4(d_model, 16, 32, 64, decay_bias=3.8, lexical_mode=False, res_scale=res_scale, dropout=dropout),
            DeltaHebbianMemBankV4(d_model, 16, 32, 64, decay_bias=4.5, lexical_mode=True,  res_scale=res_scale, dropout=dropout),
        ])

        # Persistent Global Salience Topic Anchor M_topic (exact causal cumsum, O(1) streaming state!)
        self.topic_sal = nn.Linear(d_model, 1)
        nn.init.zeros_(self.topic_sal.bias)
        self.topic_inject = nn.ModuleDict({
            '3': nn.Linear(d_model, d_model, bias=False),
            '5': nn.Linear(d_model, d_model, bias=False),
            '7': nn.Linear(d_model, d_model, bias=False),
        })
        for m in self.topic_inject.values():
            nn.init.normal_(m.weight, std=0.01)

        # Direct anti-ghost lexical copy vote from Bank 2 (lexical_mode=True)
        self.copy_gate_net = nn.Sequential(nn.Linear(d_model + 1, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.normal_(self.copy_gate_net[-1].weight, std=1e-2)
        nn.init.constant_(self.copy_gate_net[-1].bias, -2.5)
        self.copy_scale = nn.Parameter(torch.tensor(8.0))

        self.final_ln = nn.LayerNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(vocab))

    def init_state(self, b, device):
        return (
            [a.init_state(b, device) for a in self.alifs],
            [m.init_state(b, device) for m in self.mems],
            torch.zeros(b, self.d_model, device=device, dtype=torch.float32),  # topic_num
            torch.zeros(b, 1, device=device, dtype=torch.float32),             # topic_den
        )

    def forward_seq(self, x_seq, *, use_bf16=True, return_aux=False):
        B, T = x_seq.shape
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            emb_seq = self.emb(x_seq)                                  # [B, T, D]
            h = self.emb_drop(emb_seq)
            sal = torch.sigmoid(self.topic_sal(emb_seq).float())       # [B, T, 1]
        # Exact causal global topic anchor (previous tokens only -> shifted by 1 so zero leakage!)
        emb_f = emb_seq.float()
        num = torch.cumsum(sal * emb_f, dim=1)
        den = torch.cumsum(sal, dim=1)
        topic_curr = num / den.clamp_min(1e-4)                         # [B, T, D]
        topic_prev = F.pad(topic_curr[:, :-1, :], (0, 0, 1, 0))        # [B, T, D]

        srs = []
        r_lex = None
        for l in range(self.n_layers):
            extra = None
            ls = str(l)
            if ls in self.topic_inject:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    extra = self.topic_inject[ls](topic_prev.to(h.dtype))
            h, sr = self.alifs[l].forward_seq(h, extra_drive=extra, use_bf16=use_bf16)
            srs.append(sr)
            if l in self.mem_layers:
                bi = self.mem_layers[l]
                h, r_m = self.mems[bi].forward_seq(h, emb_seq=emb_seq if bi == 2 else None, use_bf16=use_bf16)
                if bi == 2:
                    r_lex = r_m
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                h = self.ffns[l](h)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            h_fin = self.final_ln(h)
            z_main = F.linear(h_fin, self.emb.weight, self.out_bias)
            # Direct lexical copy vote from Bank 2 (Delta-Rule lexical memory)
            r_norm_val = r_lex.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            g_copy = F.softplus(self.copy_scale) * torch.sigmoid(
                self.copy_gate_net(torch.cat((h_fin, r_norm_val.to(h_fin.dtype)), dim=-1))
            )
            emb_norm = norm_vec(self.emb.weight, dim=-1)
            z_copy = g_copy * F.linear(norm_vec(r_lex.to(h_fin.dtype), dim=-1), emb_norm)
            logits = (z_main + z_copy).float().reshape(B * T, self.vocab)

        if return_aux:
            return logits, srs
        return logits

    def step_infer(self, full_st, tok, *, aux=False):
        alif_sts, mem_sts, t_num, t_den = full_st
        emb_t = self.emb(tok).float()                                  # [B, D]
        h = emb_t
        sal = torch.sigmoid(self.topic_sal(emb_t))                     # [B, 1]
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
                h, mst, r_m = self.mems[bi].step_infer(h, mem_sts[bi], emb_t=emb_t if bi == 2 else None)
                new_mem_sts[bi] = mst
                if bi == 2:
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


if __name__ == '__main__':
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(7)

    model = E2MPSpikingV4(dropout=0.0).to(device)
    n_tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_emb = model.emb.weight.numel()
    print(f"V4 PARAMS: total={n_tot:,} (tied_emb={n_emb:,}, pure_backbone+3M={n_tot-n_emb:,})", flush=True)

    # 1. Exact train vs streaming inference equivalence in fp32
    model.eval()
    x_eq = torch.randint(1, 49000, (2, 24), device=device)
    with torch.no_grad():
        z_seq = model.forward_seq(x_eq, use_bf16=False)
        st = model.init_state(2, device)
        zl = []
        for t in range(24):
            st, zt, _ = model.step_infer(st, x_eq[:, t])
            zl.append(zt)
        z_inf = torch.stack(zl, dim=1).reshape(2 * 24, model.vocab)
        diff = (z_seq - z_inf).abs()
        print(f"[V4 EQUIV train vs infer fp32] max_abs={diff.max().item():.3e} mean_abs={diff.mean().item():.3e}", flush=True)

    # 2. Full end-to-end training speed benchmark on GB10 (bf16 GEMMs + fp32 spiking/memory)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = E2MPSpikingV4(dropout=0.06).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for (bs, seq_len) in [(16, 512), (24, 512), (32, 512), (16, 1024)]:
        try:
            x = torch.randint(1, 49000, (bs, seq_len), device=device)
            y = torch.randint(1, 49000, (bs, seq_len), device=device)
            # Warmup
            opt.zero_grad(set_to_none=True)
            z, srs = model.forward_seq(x, use_bf16=True, return_aux=True)
            (F.cross_entropy(z, y.reshape(-1)) + 0.1 * sum((s - 0.15)**2 for s in srs)).backward()
            opt.step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            t0 = time.monotonic()
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                z, srs = model.forward_seq(x, use_bf16=True, return_aux=True)
                (F.cross_entropy(z, y.reshape(-1)) + 0.1 * sum((s - 0.15)**2 for s in srs)).backward()
                opt.step()
            torch.cuda.synchronize()
            dt = (time.monotonic() - t0) / 3.0
            tok_s = (bs * seq_len) / dt
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"[V4 BENCH BS={bs:2d} T={seq_len:4d}] {dt:.3f}s/step -> {tok_s:7,.0f} tok/s (peak={mem:.2f}GB) spk={[round(s.item(),2) for s in srs]}", flush=True)
        except RuntimeError as e:
            print(f"[V4 BENCH BS={bs} T={seq_len}] ERR: {e}", flush=True)
            torch.cuda.empty_cache()
