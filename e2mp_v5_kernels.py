"""E2-MP Spiking v5 Triton Fused Kernels:
- Reuses verified zero-loop ALIF cortical-column scan (any C_COL, e.g. 40x32=1280)
- Generalizes Delta-Rule Hebbian fast-weight scan to K=64, V=64 (2x orthogonal capacity!) as well as K=32, V=64.
"""
import time
import torch
import e2mp_v4_kernels as K4

triton_alif_col_scan = K4.triton_alif_col_scan


class _TritonDeltaMemScanV5Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, q, decay, eta, chk):
        k = k.contiguous().float()
        v = v.contiguous().float()
        q = q.contiguous().float()
        decay = decay.contiguous().float()
        eta = eta.contiguous().float()
        B, T, H, K = k.shape
        V = v.shape[-1]
        assert K in (32, 64) and V == 64, f"Unsupported (K={K}, V={V})"
        n_chk = (T + chk - 1) // chk

        r = torch.empty_like(v)
        m_chk = torch.empty((B, n_chk, H, K, V), device=k.device, dtype=torch.float32)

        K4._delta_mem_fwd_kernel[(B, H)](
            k, v, q, decay, eta, r, m_chk,
            B, T, H, K=K, V=V, CHK=chk,
        )
        ctx.K = K
        ctx.V = V
        ctx.CHK = chk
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

        K4._delta_mem_bwd_kernel[(B, H)](
            dr, k, v, q, decay, eta, m_chk,
            dk, dv, dq, ddecay, deta,
            B, T, H, K=ctx.K, V=ctx.V, CHK=ctx.CHK,
        )
        return dk, dv, dq, ddecay, deta, None


def triton_delta_mem_scan(k, v, q, decay, eta, chk=8):
    return _TritonDeltaMemScanV5Fn.apply(k, v, q, decay, eta, chk)


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # 1. Verify K=64, V=64 exact fp32 equivalence vs eager PyTorch
    B, T, H, K_dim, V_dim = 2, 64, 4, 64, 64
    k = torch.randn(B, T, H, K_dim, device=device, requires_grad=True)
    v = torch.randn(B, T, H, V_dim, device=device, requires_grad=True)
    q = torch.randn(B, T, H, K_dim, device=device, requires_grad=True)
    dec = (0.85 + 0.145 * torch.rand(B, T, H, device=device)).requires_grad_(True)
    eta = (0.5 * torch.rand(B, T, H, device=device)).requires_grad_(True)

    # Eager reference
    k_e = k.detach().clone().requires_grad_(True)
    v_e = v.detach().clone().requires_grad_(True)
    q_e = q.detach().clone().requires_grad_(True)
    dec_e = dec.detach().clone().requires_grad_(True)
    eta_e = eta.detach().clone().requires_grad_(True)

    M = torch.zeros(B, H, K_dim, V_dim, device=device)
    outs = []
    for t in range(T):
        kt, vt, qt = k_e[:, t], v_e[:, t], q_e[:, t]
        dt = dec_e[:, t].view(B, H, 1, 1)
        et = eta_e[:, t].view(B, H, 1, 1)
        v_old = torch.einsum("bhk,bhkv->bhv", kt, M)
        M = dt * M + et * torch.einsum("bhk,bhv->bhkv", kt, vt - v_old)
        outs.append(torch.einsum("bhk,bhkv->bhv", qt, M))
    r_e = torch.stack(outs, dim=1)
    g = torch.randn_like(r_e)
    (r_e * g).sum().backward()

    r_t = triton_delta_mem_scan(k, v, q, dec, eta, chk=8)
    (r_t * g).sum().backward()

    print("V5 DELTA K=64 EQUIV:", {
        "fwd_max": float((r_t - r_e).abs().max()),
        "dk_max": float((k.grad - k_e.grad).abs().max()),
        "dv_max": float((v.grad - v_e.grad).abs().max()),
        "dq_max": float((q.grad - q_e.grad).abs().max()),
        "ddec_max": float((dec.grad - dec_e.grad).abs().max()),
        "deta_max": float((eta.grad - eta_e.grad).abs().max()),
    }, flush=True)

    # 2. Speed benchmark: K=64 vs K=32 at B=8, T=2048, H=20
    for Kd in (32, 64):
        for chk in (8, 16):
            B2, T2, H2 = 8, 2048, 20
            kb = torch.randn(B2, T2, H2, Kd, device=device, requires_grad=True)
            vb = torch.randn(B2, T2, H2, 64, device=device, requires_grad=True)
            qb = torch.randn(B2, T2, H2, Kd, device=device, requires_grad=True)
            db = (0.95 * torch.ones(B2, T2, H2, device=device)).requires_grad_(True)
            eb = (0.2 * torch.ones(B2, T2, H2, device=device)).requires_grad_(True)
            for _ in range(2):
                out = triton_delta_mem_scan(kb, vb, qb, db, eb, chk=chk)
                out.sum().backward()
            torch.cuda.synchronize()
            t0 = time.monotonic()
            for _ in range(5):
                out = triton_delta_mem_scan(kb, vb, qb, db, eb, chk=chk)
                out.sum().backward()
            torch.cuda.synchronize()
            dt = (time.monotonic() - t0) / 5.0
            print(f"SPEED Delta(K={Kd}, V=64, H=20, B=8, T=2048, chk={chk}): {dt*1000:.2f} ms ({B2*T2/dt:,.0f} tok/s/bank)", flush=True)
