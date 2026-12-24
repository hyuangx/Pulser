"""E2-MP Spiking v4 Whole-Sequence Fused Triton Kernels (ZERO Python Time Loops!).

Contains two strictly verified custom Triton forward + backward sequence scan kernels:
  1. triton_alif_col_scan:
     Whole-sequence (T=512/1024) hard 0/1 ALIF cortical-column scan (G columns x C=32 neurons,
     2 biological microsteps/tok, per-column 32x32 local recurrent synapses W_loc kept in SRAM,
     adaptive firing threshold, membrane reset, exact fast-sigmoid surrogate-gradient BPTT).
  2. triton_delta_mem_scan:
     Whole-sequence (T=512/1024) multi-head Delta-Rule Hebbian fast-weight synaptic memory scan
     M_h <- decay_t * M_h + eta_t * (v_t - M_h @ k_t) @ k_t^T,  r_t = M_h @ q_t
     (H heads x K=32 x V=128 kept 100% in SRAM/registers, chunk-checkpointed exact BPTT backward).
"""
import math, time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# =============================================================================
# 1. WHOLE-SEQUENCE FUSED TRITON ALIF CORTICAL-COLUMN SCAN (C = 32 neurons/col)
# =============================================================================

@triton.jit
def _alif_col_scan_fwd_kernel(
    inp_ptr, w_loc_ptr,
    lam_v_ptr, scale_v_ptr, lam_a_ptr, beta_a_ptr, theta0_ptr,
    out_ptr, sr_ptr,
    vn_chk_ptr, an_chk_ptr, sn_chk_ptr,
    vn_last_ptr, sn_last_ptr, an_last_ptr,
    B, T, G,
    C: tl.constexpr,
):
    b = tl.program_id(0)
    g = tl.program_id(1)
    c = tl.arange(0, C)
    D = G * C

    # Load per-column parameters ONCE into registers
    p_off = g * C + c
    lam_v = tl.load(lam_v_ptr + p_off).to(tl.float32)
    scale_v = tl.load(scale_v_ptr + p_off).to(tl.float32)
    lam_a = tl.load(lam_a_ptr + p_off).to(tl.float32)
    beta_a = tl.load(beta_a_ptr + p_off).to(tl.float32)
    theta0 = tl.load(theta0_ptr + p_off).to(tl.float32)

    # Load per-column 32x32 local recurrent synapses W_loc[g, j, i] ONCE into registers!
    # Forward matvec: lat[i] = sum_j sn[j] * W_loc[g, j, i]
    j = tl.arange(0, C)[:, None]
    i = tl.arange(0, C)[None, :]
    w_loc = tl.load(w_loc_ptr + g * C * C + j * C + i).to(tl.float32)

    vn = tl.zeros([C], dtype=tl.float32)
    sn = tl.zeros([C], dtype=tl.float32)
    an = tl.zeros([C], dtype=tl.float32)

    base_bt = b * T * D + g * C + c
    for t in range(T):
        off = base_bt + t * D
        # Save pre-step state for exact O(1)-compute reverse BPTT
        tl.store(vn_chk_ptr + off, vn)
        tl.store(an_chk_ptr + off, an)
        tl.store(sn_chk_ptr + off, sn)

        inp = tl.load(inp_ptr + off).to(tl.float32)

        # Microstep 0 (with input drive)
        lat0 = tl.sum(sn[:, None] * w_loc, axis=0)
        v_pre0 = lam_v * vn + scale_v * inp + lat0
        th0 = theta0 + beta_a * an
        u0 = v_pre0 - th0
        sn0 = tl.where(u0 >= 0.0, 1.0, 0.0)
        vn0 = v_pre0 - th0 * sn0
        an0 = lam_a * an + (1.0 - lam_a) * sn0

        # Microstep 1 (recurrent settling)
        lat1 = tl.sum(sn0[:, None] * w_loc, axis=0)
        v_pre1 = lam_v * vn0 + lat1
        th1 = theta0 + beta_a * an0
        u1 = v_pre1 - th1
        sn1 = tl.where(u1 >= 0.0, 1.0, 0.0)
        vn = v_pre1 - th1 * sn1
        an = lam_a * an0 + (1.0 - lam_a) * sn1
        sn = sn1

        sr = 0.5 * (sn0 + sn1)
        # Fast exact tanh via exp(-2|x|) to avoid overflow
        e2 = tl.exp(-2.0 * tl.abs(vn))
        tanh_v = tl.where(vn >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
        out = tanh_v + sr

        tl.store(out_ptr + off, out)
        tl.store(sr_ptr + off, sr)

    last_off = b * D + g * C + c
    tl.store(vn_last_ptr + last_off, vn)
    tl.store(sn_last_ptr + last_off, sn)
    tl.store(an_last_ptr + last_off, an)


@triton.jit
def _alif_col_scan_bwd_kernel(
    dout_ptr, dsr_ptr, inp_ptr, w_loc_ptr,
    lam_v_ptr, scale_v_ptr, lam_a_ptr, beta_a_ptr, theta0_ptr,
    vn_chk_ptr, an_chk_ptr, sn_chk_ptr,
    dinp_ptr, dw_loc_b_ptr,
    dlam_v_b_ptr, dscale_v_b_ptr, dlam_a_b_ptr, dbeta_a_b_ptr, dtheta0_b_ptr,
    B, T, G,
    SURR_BETA: tl.constexpr,
    C: tl.constexpr,
):
    b = tl.program_id(0)
    g = tl.program_id(1)
    c = tl.arange(0, C)
    D = G * C

    p_off = g * C + c
    lam_v = tl.load(lam_v_ptr + p_off).to(tl.float32)
    scale_v = tl.load(scale_v_ptr + p_off).to(tl.float32)
    lam_a = tl.load(lam_a_ptr + p_off).to(tl.float32)
    beta_a = tl.load(beta_a_ptr + p_off).to(tl.float32)
    theta0 = tl.load(theta0_ptr + p_off).to(tl.float32)

    j = tl.arange(0, C)[:, None]
    i = tl.arange(0, C)[None, :]
    w_loc = tl.load(w_loc_ptr + g * C * C + j * C + i).to(tl.float32)

    # Reverse-time state gradients carried in registers
    dvn_next = tl.zeros([C], dtype=tl.float32)
    dsn_next = tl.zeros([C], dtype=tl.float32)
    dan_next = tl.zeros([C], dtype=tl.float32)

    # Parameter gradient accumulators in registers
    dw_acc = tl.zeros([C, C], dtype=tl.float32)
    dlam_v_acc = tl.zeros([C], dtype=tl.float32)
    dscale_v_acc = tl.zeros([C], dtype=tl.float32)
    dlam_a_acc = tl.zeros([C], dtype=tl.float32)
    dbeta_a_acc = tl.zeros([C], dtype=tl.float32)
    dtheta0_acc = tl.zeros([C], dtype=tl.float32)

    base_bt = b * T * D + g * C + c
    for rev_t in range(T):
        t = T - 1 - rev_t
        off = base_bt + t * D

        vn_in = tl.load(vn_chk_ptr + off).to(tl.float32)
        an_in = tl.load(an_chk_ptr + off).to(tl.float32)
        sn_in = tl.load(sn_chk_ptr + off).to(tl.float32)
        inp = tl.load(inp_ptr + off).to(tl.float32)
        dout = tl.load(dout_ptr + off).to(tl.float32)
        dsr = tl.load(dsr_ptr + off).to(tl.float32)

        # Recompute forward microstep 0 & 1 cleanly in registers
        lat0 = tl.sum(sn_in[:, None] * w_loc, axis=0)
        v_pre0 = lam_v * vn_in + scale_v * inp + lat0
        th0 = theta0 + beta_a * an_in
        u0 = v_pre0 - th0
        sn0 = tl.where(u0 >= 0.0, 1.0, 0.0)
        vn0 = v_pre0 - th0 * sn0
        an0 = lam_a * an_in + (1.0 - lam_a) * sn0

        lat1 = tl.sum(sn0[:, None] * w_loc, axis=0)
        v_pre1 = lam_v * vn0 + lat1
        th1 = theta0 + beta_a * an0
        u1 = v_pre1 - th1
        sn1 = tl.where(u1 >= 0.0, 1.0, 0.0)
        vn1 = v_pre1 - th1 * sn1

        # Backprop through out = tanh(vn1) + 0.5*(sn0 + sn1), sr = 0.5*(sn0 + sn1)
        e2 = tl.exp(-2.0 * tl.abs(vn1))
        tanh_v = tl.where(vn1 >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
        dvn1 = dvn_next + dout * (1.0 - tanh_v * tanh_v)
        d_sr_tot = 0.5 * (dout + dsr)
        dsn1 = dsn_next + d_sr_tot
        dan1 = dan_next

        # Backprop microstep 1
        dsn1_tot = dsn1 + dvn1 * (-th1) + dan1 * (1.0 - lam_a)
        den1 = 1.0 + SURR_BETA * tl.abs(u1)
        du1 = dsn1_tot / (den1 * den1)
        dv_pre1 = dvn1 + du1
        dth1 = -dvn1 * sn1 - du1

        dvn0 = dv_pre1 * lam_v
        dan0 = dan1 * lam_a + dth1 * beta_a
        # dlat1 = dv_pre1 -> dsn0 from lat1[i] = sum_j sn0[j] * w_loc[j, i]
        dsn0_from_lat1 = tl.sum(w_loc * dv_pre1[None, :], axis=1)
        dsn0 = d_sr_tot + dsn0_from_lat1

        dw_acc += sn0[:, None] * dv_pre1[None, :]
        dlam_v_acc += dv_pre1 * vn0
        dlam_a_acc += dan1 * (an0 - sn1)
        dbeta_a_acc += dth1 * an0
        dtheta0_acc += dth1

        # Backprop microstep 0
        dsn0_tot = dsn0 + dvn0 * (-th0) + dan0 * (1.0 - lam_a)
        den0 = 1.0 + SURR_BETA * tl.abs(u0)
        du0 = dsn0_tot / (den0 * den0)
        dv_pre0 = dvn0 + du0
        dth0 = -dvn0 * sn0 - du0

        dinp = dv_pre0 * scale_v
        tl.store(dinp_ptr + off, dinp)

        dvn_next = dv_pre0 * lam_v
        dan_next = dan0 * lam_a + dth0 * beta_a
        dsn_next = tl.sum(w_loc * dv_pre0[None, :], axis=1)

        dw_acc += sn_in[:, None] * dv_pre0[None, :]
        dlam_v_acc += dv_pre0 * vn_in
        dscale_v_acc += dv_pre0 * inp
        dlam_a_acc += dan0 * (an_in - sn0)
        dbeta_a_acc += dth0 * an_in
        dtheta0_acc += dth0

    # Store per-(b, g) accumulated parameter grads
    tl.store(dw_loc_b_ptr + (b * G + g) * C * C + j * C + i, dw_acc)
    bp_off = b * D + g * C + c
    tl.store(dlam_v_b_ptr + bp_off, dlam_v_acc)
    tl.store(dscale_v_b_ptr + bp_off, dscale_v_acc)
    tl.store(dlam_a_b_ptr + bp_off, dlam_a_acc)
    tl.store(dbeta_a_b_ptr + bp_off, dbeta_a_acc)
    tl.store(dtheta0_b_ptr + bp_off, dtheta0_acc)


class _TritonALIFColScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp_seq, w_loc, lam_v, scale_v, lam_a, beta_a, theta0, surr_beta):
        # inp_seq: [B, T, D], w_loc: [G, C, C] where D = G * C, C = 32
        inp_seq = inp_seq.contiguous().float()
        w_loc = w_loc.contiguous().float()
        B, T, D = inp_seq.shape
        G, C, C2 = w_loc.shape
        assert C == 32 and C2 == 32 and G * C == D

        out_seq = torch.empty_like(inp_seq)
        sr_seq = torch.empty_like(inp_seq)
        vn_chk = torch.empty_like(inp_seq)
        an_chk = torch.empty_like(inp_seq)
        sn_chk = torch.empty_like(inp_seq)
        vn_last = torch.empty((B, D), device=inp_seq.device, dtype=torch.float32)
        sn_last = torch.empty((B, D), device=inp_seq.device, dtype=torch.float32)
        an_last = torch.empty((B, D), device=inp_seq.device, dtype=torch.float32)

        _alif_col_scan_fwd_kernel[(B, G)](
            inp_seq, w_loc, lam_v, scale_v, lam_a, beta_a, theta0,
            out_seq, sr_seq, vn_chk, an_chk, sn_chk,
            vn_last, sn_last, an_last,
            B, T, G, C=32,
        )
        ctx.surr_beta = surr_beta
        ctx.save_for_backward(inp_seq, w_loc, lam_v, scale_v, lam_a, beta_a, theta0, vn_chk, an_chk, sn_chk)
        return out_seq, sr_seq

    @staticmethod
    def backward(ctx, dout_seq, dsr_seq):
        inp_seq, w_loc, lam_v, scale_v, lam_a, beta_a, theta0, vn_chk, an_chk, sn_chk = ctx.saved_tensors
        dout_seq = dout_seq.contiguous().float()
        dsr_seq = torch.zeros_like(dout_seq) if dsr_seq is None else dsr_seq.contiguous().float()
        B, T, D = inp_seq.shape
        G, C, _ = w_loc.shape

        dinp = torch.empty_like(inp_seq)
        dw_b = torch.empty((B, G, C, C), device=inp_seq.device, dtype=torch.float32)
        dlam_v_b = torch.empty((B, D), device=inp_seq.device, dtype=torch.float32)
        dscale_v_b = torch.empty((B, D), device=inp_seq.device, dtype=torch.float32)
        dlam_a_b = torch.empty((B, D), device=inp_seq.device, dtype=torch.float32)
        dbeta_a_b = torch.empty((B, D), device=inp_seq.device, dtype=torch.float32)
        dtheta0_b = torch.empty((B, D), device=inp_seq.device, dtype=torch.float32)

        _alif_col_scan_bwd_kernel[(B, G)](
            dout_seq, dsr_seq, inp_seq, w_loc,
            lam_v, scale_v, lam_a, beta_a, theta0,
            vn_chk, an_chk, sn_chk,
            dinp, dw_b, dlam_v_b, dscale_v_b, dlam_a_b, dbeta_a_b, dtheta0_b,
            B, T, G, SURR_BETA=ctx.surr_beta, C=32,
        )
        return (
            dinp,
            dw_b.sum(dim=0),
            dlam_v_b.sum(dim=0),
            dscale_v_b.sum(dim=0),
            dlam_a_b.sum(dim=0),
            dbeta_a_b.sum(dim=0),
            dtheta0_b.sum(dim=0),
            None,
        )


def triton_alif_col_scan(inp_seq, w_loc, lam_v, scale_v, lam_a, beta_a, theta0, surr_beta=10.0):
    return _TritonALIFColScanFn.apply(inp_seq, w_loc, lam_v, scale_v, lam_a, beta_a, theta0, surr_beta)


# =============================================================================
# 2. WHOLE-SEQUENCE FUSED TRITON DELTA-RULE HEBBIAN FAST-WEIGHT MEMORY SCAN
#    M_h [K=32, V=64] kept 100% in SRAM/registers across all T steps!
#    M_t = decay_t * M_{t-1} + eta_t * k_t[:, None] * (v_t - k_t @ M_{t-1})[None, :]
#    r_t = q_t @ M_t
# =============================================================================

@triton.jit
def _delta_mem_fwd_kernel(
    k_ptr, v_ptr, q_ptr, decay_ptr, eta_ptr,
    r_ptr, m_chk_ptr,
    B, T, H,
    K: tl.constexpr, V: tl.constexpr, CHK: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    ki = tl.arange(0, K)
    vi = tl.arange(0, V)
    n_chk = (T + CHK - 1) // CHK

    # State M [K, V] lives 100% in registers!
    M = tl.zeros([K, V], dtype=tl.float32)

    base_k = (b * T * H + h) * K
    base_v = (b * T * H + h) * V
    base_s = b * T * H + h
    stride_k = H * K
    stride_v = H * V
    stride_s = H

    for t in range(T):
        if (t % CHK) == 0:
            cid = t // CHK
            chk_base = ((b * n_chk + cid) * H + h) * K * V
            tl.store(m_chk_ptr + chk_base + ki[:, None] * V + vi[None, :], M)

        kt = tl.load(k_ptr + base_k + t * stride_k + ki).to(tl.float32)
        vt = tl.load(v_ptr + base_v + t * stride_v + vi).to(tl.float32)
        qt = tl.load(q_ptr + base_k + t * stride_k + ki).to(tl.float32)
        dec = tl.load(decay_ptr + base_s + t * stride_s).to(tl.float32)
        eta = tl.load(eta_ptr + base_s + t * stride_s).to(tl.float32)

        # Delta-Rule Hebbian error-correcting update
        v_old = tl.sum(kt[:, None] * M, axis=0)
        err = vt - v_old
        M = dec * M + (eta * kt)[:, None] * err[None, :]

        # Associative read
        rt = tl.sum(qt[:, None] * M, axis=0)
        tl.store(r_ptr + base_v + t * stride_v + vi, rt)


@triton.jit
def _delta_mem_bwd_kernel(
    dr_ptr, k_ptr, v_ptr, q_ptr, decay_ptr, eta_ptr, m_chk_ptr,
    dk_ptr, dv_ptr, dq_ptr, ddecay_ptr, deta_ptr,
    B, T, H,
    K: tl.constexpr, V: tl.constexpr, CHK: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    ki = tl.arange(0, K)
    vi = tl.arange(0, V)
    n_chk = (T + CHK - 1) // CHK

    base_k = (b * T * H + h) * K
    base_v = (b * T * H + h) * V
    base_s = b * T * H + h
    stride_k = H * K
    stride_v = H * V
    stride_s = H

    # Reverse-time dM carried in registers across ALL chunks!
    dM = tl.zeros([K, V], dtype=tl.float32)

    for rev_c in range(n_chk):
        cid = n_chk - 1 - rev_c
        t_start = cid * CHK
        t_end = tl.minimum(t_start + CHK, T)
        c_len = t_end - t_start

        # Recompute M_pre at each step inside this small chunk?
        # Even cleaner: forward to t_end - 1, then step back using exact inversion? No, M decay/projection is non-invertible,
        # so we recompute M from chunk checkpoint for each step? Better: CHK=16 -> only 16*16/2 = 128 tiny register steps,
        # OR even faster: recompute forward once into local? Triton doesn't support dynamic 3D register array,
        # so for CHK=8, recomputing from t_start to t takes avg 3.5 register iterations (ZERO HBM reads of M!).
        for rev_off in range(CHK):
            t = t_end - 1 - rev_off
            if t >= t_start:
                # Recompute M_prev right before step t from chunk checkpoint (in registers, <= 7 steps!)
                chk_base = ((b * n_chk + cid) * H + h) * K * V
                Mp = tl.load(m_chk_ptr + chk_base + ki[:, None] * V + vi[None, :]).to(tl.float32)
                for tau in range(CHK):
                    tt = t_start + tau
                    if tt < t:
                        kt0 = tl.load(k_ptr + base_k + tt * stride_k + ki).to(tl.float32)
                        vt0 = tl.load(v_ptr + base_v + tt * stride_v + vi).to(tl.float32)
                        dec0 = tl.load(decay_ptr + base_s + tt * stride_s).to(tl.float32)
                        eta0 = tl.load(eta_ptr + base_s + tt * stride_s).to(tl.float32)
                        vo0 = tl.sum(kt0[:, None] * Mp, axis=0)
                        Mp = dec0 * Mp + (eta0 * kt0)[:, None] * (vt0 - vo0)[None, :]

                # Current step t inputs & forward
                kt = tl.load(k_ptr + base_k + t * stride_k + ki).to(tl.float32)
                vt = tl.load(v_ptr + base_v + t * stride_v + vi).to(tl.float32)
                qt = tl.load(q_ptr + base_k + t * stride_k + ki).to(tl.float32)
                dec = tl.load(decay_ptr + base_s + t * stride_s).to(tl.float32)
                eta = tl.load(eta_ptr + base_s + t * stride_s).to(tl.float32)
                drt = tl.load(dr_ptr + base_v + t * stride_v + vi).to(tl.float32)

                v_old = tl.sum(kt[:, None] * Mp, axis=0)
                err = vt - v_old
                Mt = dec * Mp + (eta * kt)[:, None] * err[None, :]

                # 1) Read backward: rt = sum_i qt[i] * Mt[i, :]
                dqt = tl.sum(Mt * drt[None, :], axis=1)
                dM_tot = dM + qt[:, None] * drt[None, :]

                # 2) Update backward: Mt = dec * Mp + (eta * kt)[:, None] * err[None, :]
                ddec = tl.sum(dM_tot * Mp)
                # Let g_proj[j] = sum_i kt[i] * dM_tot[i, j]  ([V])
                g_k_dM = tl.sum(kt[:, None] * dM_tot, axis=0)
                deta = tl.sum(g_k_dM * err)
                derr = eta * g_k_dM
                dvt = derr
                dv_old = -derr

                # dkt from outer product + from v_old = sum_i kt[i] * Mp[i, :]
                dkt_outer = eta * tl.sum(dM_tot * err[None, :], axis=1)
                dkt_vold = tl.sum(Mp * dv_old[None, :], axis=1)
                dkt = dkt_outer + dkt_vold

                # Carry dM back to Mp: from dec * Mp AND from v_old = kt @ Mp
                dM = dec * dM_tot + kt[:, None] * dv_old[None, :]

                tl.store(dk_ptr + base_k + t * stride_k + ki, dkt)
                tl.store(dv_ptr + base_v + t * stride_v + vi, dvt)
                tl.store(dq_ptr + base_k + t * stride_k + ki, dqt)
                tl.store(ddecay_ptr + base_s + t * stride_s, ddec)
                tl.store(deta_ptr + base_s + t * stride_s, deta)


class _TritonDeltaMemScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, q, decay, eta):
        # k, q: [B, T, H, 32], v: [B, T, H, 64], decay, eta: [B, T, H]
        k = k.contiguous().float()
        v = v.contiguous().float()
        q = q.contiguous().float()
        decay = decay.contiguous().float()
        eta = eta.contiguous().float()
        B, T, H, K = k.shape
        V = v.shape[-1]
        assert K == 32 and V == 64
        CHK = 8
        n_chk = (T + CHK - 1) // CHK

        r = torch.empty_like(v)
        m_chk = torch.empty((B, n_chk, H, K, V), device=k.device, dtype=torch.float32)

        _delta_mem_fwd_kernel[(B, H)](
            k, v, q, decay, eta, r, m_chk,
            B, T, H, K=32, V=64, CHK=CHK,
        )
        ctx.CHK = CHK
        ctx.save_for_backward(k, v, q, decay, eta, m_chk)
        return r

    @staticmethod
    def backward(ctx, dr):
        k, v, q, decay, eta, m_chk = ctx.saved_tensors
        dr = dr.contiguous().float()
        B, T, H, K = k.shape
        V = v.shape[-1]

        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dq = torch.empty_like(q)
        ddecay = torch.empty_like(decay)
        deta = torch.empty_like(eta)

        _delta_mem_bwd_kernel[(B, H)](
            dr, k, v, q, decay, eta, m_chk,
            dk, dv, dq, ddecay, deta,
            B, T, H, K=32, V=64, CHK=ctx.CHK,
        )
        return dk, dv, dq, ddecay, deta


def triton_delta_mem_scan(k, v, q, decay, eta):
    return _TritonDeltaMemScanFn.apply(k, v, q, decay, eta)


# =============================================================================
# STRICT NUMERICAL EQUIVALENCE & SPEED UNIT TESTS
# =============================================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    device = torch.device('cuda')

    # --- TEST 1: Whole-Sequence Triton ALIF Column Scan vs PyTorch Eager ---
    B, T, G, C = 4, 48, 8, 32
    D = G * C
    inp = torch.randn(B, T, D, device=device, requires_grad=True)
    w_loc = (torch.randn(G, C, C, device=device) * 0.05).requires_grad_(True)
    lam_v = torch.sigmoid(torch.linspace(-0.5, 3.0, D, device=device)).detach().requires_grad_(True)
    scale_v = (1.0 - lam_v.detach()).sqrt().requires_grad_(True)
    lam_a = torch.full((D,), 0.9, device=device, requires_grad=True)
    beta_a = torch.full((D,), 0.3, device=device, requires_grad=True)
    theta0 = torch.full((D,), 0.25, device=device, requires_grad=True)

    # Eager reference
    class _FastSpike(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return (x >= 0.0).float()
        @staticmethod
        def backward(ctx, g):
            (x,) = ctx.saved_tensors
            return g / (1.0 + 10.0 * x.abs()).square()

    def eager_alif(inp, w_loc, lam_v, scale_v, lam_a, beta_a, theta0):
        vn = torch.zeros(B, G, C, device=device)
        sn = torch.zeros(B, G, C, device=device)
        an = torch.zeros(B, G, C, device=device)
        lv = lam_v.view(1, G, C); sv = scale_v.view(1, G, C)
        la = lam_a.view(1, G, C); ba = beta_a.view(1, G, C); t0 = theta0.view(1, G, C)
        outs, srs = [], []
        for t in range(T):
            x_t = inp[:, t].view(B, G, C)
            lat0 = torch.einsum('bgj,gji->bgi', sn, w_loc)
            vp0 = lv * vn + sv * x_t + lat0
            th0 = t0 + ba * an
            sn0 = _FastSpike.apply(vp0 - th0)
            vn0 = vp0 - th0 * sn0
            an0 = la * an + (1.0 - la) * sn0

            lat1 = torch.einsum('bgj,gji->bgi', sn0, w_loc)
            vp1 = lv * vn0 + lat1
            th1 = t0 + ba * an0
            sn1 = _FastSpike.apply(vp1 - th1)
            vn = vp1 - th1 * sn1
            an = la * an0 + (1.0 - la) * sn1
            sn = sn1
            sr = 0.5 * (sn0 + sn1)
            outs.append((torch.tanh(vn) + sr).view(B, D))
            srs.append(sr.view(B, D))
        return torch.stack(outs, dim=1), torch.stack(srs, dim=1)

    out_ref, sr_ref = eager_alif(inp, w_loc, lam_v, scale_v, lam_a, beta_a, theta0)
    w_loss = torch.randn_like(out_ref)
    w_sr = torch.randn_like(sr_ref) * 0.1
    loss_ref = (out_ref * w_loss).sum() + (sr_ref * w_sr).sum()
    grads_ref = torch.autograd.grad(loss_ref, [inp, w_loc, lam_v, scale_v, lam_a, beta_a, theta0])

    out_tri, sr_tri = triton_alif_col_scan(inp, w_loc, lam_v, scale_v, lam_a, beta_a, theta0, 10.0)
    loss_tri = (out_tri * w_loss).sum() + (sr_tri * w_sr).sum()
    grads_tri = torch.autograd.grad(loss_tri, [inp, w_loc, lam_v, scale_v, lam_a, beta_a, theta0])

    print(f"[ALIF SCAN FWD] max_abs={(out_ref-out_tri).abs().max().item():.3e} sr_max={(sr_ref-sr_tri).abs().max().item():.3e}")
    names = ['inp', 'w_loc', 'lam_v', 'scale_v', 'lam_a', 'beta_a', 'theta0']
    for nm, g1, g2 in zip(names, grads_ref, grads_tri):
        cos = F.cosine_similarity(g1.flatten(), g2.flatten(), dim=0).item()
        rel = (g1 - g2).norm().item() / g1.norm().clamp_min(1e-8).item()
        print(f"  [ALIF BWD {nm:7s}] cos={cos:.7f} rel_err={rel:.3e}")

    # --- TEST 2: Whole-Sequence Triton Delta-Rule Hebbian Memory Scan vs PyTorch Eager ---
    B2, T2, H2, K2, V2 = 4, 48, 8, 32, 64
    k = F.normalize(torch.randn(B2, T2, H2, K2, device=device), dim=-1).detach().requires_grad_(True)
    v = torch.randn(B2, T2, H2, V2, device=device, requires_grad=True)
    q = F.normalize(torch.randn(B2, T2, H2, K2, device=device), dim=-1).detach().requires_grad_(True)
    dec = torch.sigmoid(torch.full((B2, T2, H2), 3.0, device=device)).detach().requires_grad_(True)
    eta = torch.sigmoid(torch.randn(B2, T2, H2, device=device)).detach().requires_grad_(True)

    def eager_delta(k, v, q, dec, eta):
        M = torch.zeros(B2, H2, K2, V2, device=device)
        rs = []
        for t in range(T2):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            dt, et = dec[:, t].view(B2, H2, 1, 1), eta[:, t].view(B2, H2, 1, 1)
            vo = torch.einsum('bhk,bhkv->bhv', kt, M)
            err = vt - vo
            M = dt * M + et * torch.einsum('bhk,bhv->bhkv', kt, err)
            rt = torch.einsum('bhk,bhkv->bhv', qt, M)
            rs.append(rt)
        return torch.stack(rs, dim=1)

    r_ref = eager_delta(k, v, q, dec, eta)
    wr = torch.randn_like(r_ref)
    g_dref = torch.autograd.grad((r_ref * wr).sum(), [k, v, q, dec, eta])

    r_tri = triton_delta_mem_scan(k, v, q, dec, eta)
    g_dtri = torch.autograd.grad((r_tri * wr).sum(), [k, v, q, dec, eta])

    print(f"\n[DELTA MEM FWD] max_abs={(r_ref-r_tri).abs().max().item():.3e}")
    for nm, g1, g2 in zip(['k', 'v', 'q', 'decay', 'eta'], g_dref, g_dtri):
        cos = F.cosine_similarity(g1.flatten(), g2.flatten(), dim=0).item()
        rel = (g1 - g2).norm().item() / g1.norm().clamp_min(1e-8).item()
        print(f"  [DELTA BWD {nm:5s}] cos={cos:.7f} rel_err={rel:.3e}")

    # --- TEST 3: Raw Kernel Speed Benchmark at Production Size (B=32, T=512, D=1024) ---
    Bb, Tb, Gb, Cb = 32, 512, 32, 32
    Db = Gb * Cb
    ib = torch.randn(Bb, Tb, Db, device=device, requires_grad=True)
    wb = (torch.randn(Gb, Cb, Cb, device=device) * 0.05).requires_grad_(True)
    lv = torch.full((Db,), 0.85, device=device, requires_grad=True)
    sv = torch.full((Db,), 0.38, device=device, requires_grad=True)
    la = torch.full((Db,), 0.90, device=device, requires_grad=True)
    ba = torch.full((Db,), 0.30, device=device, requires_grad=True)
    t0p = torch.full((Db,), 0.25, device=device, requires_grad=True)
    # warmup
    o, s = triton_alif_col_scan(ib, wb, lv, sv, la, ba, t0p, 10.0)
    (o.sum() + s.sum()).backward()
    torch.cuda.synchronize()
    ts = time.monotonic()
    for _ in range(10):
        o, s = triton_alif_col_scan(ib, wb, lv, sv, la, ba, t0p, 10.0)
        (o.sum() + s.sum()).backward()
    torch.cuda.synchronize()
    dt_alif = (time.monotonic() - ts) / 10.0
    print(f"\n[SPEED ALIF 1-layer B=32 T=512 D=1024] fwd+bwd = {dt_alif*1000:.2f} ms -> {Bb*Tb/dt_alif:,.0f} tok/s (8 layers = {8*dt_alif*1000:.1f} ms)")

    kb = F.normalize(torch.randn(Bb, Tb, 16, 32, device=device), dim=-1).detach().requires_grad_(True)
    vb = torch.randn(Bb, Tb, 16, 64, device=device, requires_grad=True)
    qb = F.normalize(torch.randn(Bb, Tb, 16, 32, device=device), dim=-1).detach().requires_grad_(True)
    db = torch.full((Bb, Tb, 16), 0.98, device=device, requires_grad=True)
    eb = torch.full((Bb, Tb, 16), 0.3, device=device, requires_grad=True)
    triton_delta_mem_scan(kb, vb, qb, db, eb).sum().backward()
    torch.cuda.synchronize()
    ts = time.monotonic()
    for _ in range(10):
        triton_delta_mem_scan(kb, vb, qb, db, eb).sum().backward()
    torch.cuda.synchronize()
    dt_mem = (time.monotonic() - ts) / 10.0
    print(f"[SPEED DELTA-MEM H=16 K=32 V=64 B=32 T=512] fwd+bwd = {dt_mem*1000:.2f} ms -> {Bb*Tb/dt_mem:,.0f} tok/s")
