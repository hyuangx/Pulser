import os
"""E2-MP Spiking v5 (335.4M Pure Hard-Spiking Neuromorphic LM, K=64 4-Bank Delta-Rule, T=2048):
- Stage 1 (--stage 1, default 200,000 opt steps = 6.55B fresh tokens, ~10.2 days on GB10):
    42% FineWeb-Edu(>=2.8) + 24% Full Clean Wiki-EN + 18% Cosmopedia-v2 + 10% FineMath-4plus + 4% HotpotQA + 2% Local Wiki/QA
- Stage 2 (--stage 2, default 36,000 opt steps = 1.18B ultra-high-purity tokens, ~2.0 days):
    35% FineWeb-Edu(>=3.8) + 25% Full Clean Wiki-EN + 18% FineMath-4plus + 12% Cosmopedia-v2 + 10% HotpotQA
    Cosine cooldown 1.2e-4 -> 1.0e-5.
Strictly preserves test_opened=False and locked BLIND60 / BLIND_EDU60 / BLIND_MULTIHOP.
"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_e2mp_clean1m as T
import e2mp_v5_model as V5
import e2mp_v4_train as V4T
import e2mp_v4_1_train as V41

ROOT = Path(os.environ.get("E2MP_ROOT", Path(__file__).resolve().parent))
V5_CACHE = ROOT / "runs/e2mp_v5_corpus_cache_20261212"
OLD_V4_CORPUS = ROOT / "runs/e2mp_v4_corpus_cache_20261209/corpus_v4.pt"
OLD_BLIND_EDU = ROOT / "runs/e2mp_v4_1_knowledge_cache_20261210/blind_edu60.pt"

SEED = 2026121205
BS = 8
SEQ_LEN = 2048
GRAD_ACCUM = 2          # 8 * 2048 * 2 = 32,768 tokens / optimizer step
HOM_WEIGHT = 0.10
HOM_TARGET = 0.145
DROPOUT = 0.05


def _memmap_span(rng, mm, seq_len):
    n = len(mm)
    st = rng.randint(0, n - seq_len - 2)
    return torch.from_numpy(np.array(mm[st:st + seq_len + 1], dtype=np.int64))


def _local_span(rng, toks, offs, seq_len):
    n_doc = len(offs) - 1
    out = []
    while len(out) < seq_len + 1:
        i = rng.randrange(n_doc)
        a, b = int(offs[i]), int(offs[i + 1])
        if b - a <= 4:
            continue
        if b - a > seq_len + 1 and not out:
            st = rng.randint(a, b - seq_len - 1)
            return toks[st:st + seq_len + 1].long()
        out.extend(toks[a:b].tolist())
    return torch.tensor(out[:seq_len + 1], dtype=torch.long)


def sample_v5_batch(rng, mms, local_data, bs, seq_len, stage=1):
    xs = torch.empty((bs, seq_len), dtype=torch.long)
    ys = torch.empty((bs, seq_len), dtype=torch.long)
    for b in range(bs):
        r = rng.random()
        if stage == 1:
            # 42% FineWeb-Edu + 24% Wiki-EN + 18% Cosmopedia + 10% FineMath + 4% HotpotQA + 2% Local Wiki/QA
            if r < 0.42:
                seg = _memmap_span(rng, mms["fw"], seq_len)
            elif r < 0.66:
                seg = _memmap_span(rng, mms["wiki"], seq_len)
            elif r < 0.84:
                seg = _memmap_span(rng, mms["cosmo"], seq_len)
            elif r < 0.94:
                seg = _memmap_span(rng, mms["math"], seq_len)
            elif r < 0.98:
                seg = _local_span(rng, local_data["hp_toks"], local_data["hp_offs"], seq_len)
            else:
                if rng.random() < 0.65:
                    seg = _local_span(rng, local_data["wiki_toks"], local_data["wiki_offs"], seq_len)
                else:
                    seg = _local_span(rng, local_data["qa_toks"], local_data["qa_offs"], seq_len)
        else:
            # Stage 2 Cooldown: 35% FineWeb-Edu(>=3.8) + 25% Wiki-EN + 18% FineMath + 12% Cosmopedia + 10% HotpotQA
            if r < 0.35:
                seg = _memmap_span(rng, mms["fw_hq4"], seq_len)
            elif r < 0.60:
                seg = _memmap_span(rng, mms["wiki"], seq_len)
            elif r < 0.78:
                seg = _memmap_span(rng, mms["math"], seq_len)
            elif r < 0.90:
                seg = _memmap_span(rng, mms["cosmo"], seq_len)
            else:
                seg = _local_span(rng, local_data["hp_toks"], local_data["hp_offs"], seq_len)
        xs[b] = seg[:-1]
        ys[b] = seg[1:]
    return xs, ys


def build_opt(model, lr_max, weight_decay):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "ln" in n or "bias" in n or "emb" in n or "logit" in n or "theta" in n or "beta" in n or "scale" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr_max, betas=(0.9, 0.95), eps=1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--steps", type=int, default=200000)       # opt steps (32,768 tok/opt step -> 6.55B tok)
    ap.add_argument("--eval-every", type=int, default=5000)    # every 163.8M tok (~6.1h)
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--bs", type=int, default=BS)
    ap.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    ap.add_argument("--chk", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bs = args.bs
    grad_accum = args.grad_accum
    assert bs * SEQ_LEN * grad_accum == BS * SEQ_LEN * GRAD_ACCUM, (
        f"Effective batch mismatch: {bs}*{SEQ_LEN}*{grad_accum} != {BS*SEQ_LEN*GRAD_ACCUM}"
    )

    t0 = time.monotonic()
    random.seed(SEED + args.stage)
    np.random.seed(SEED + args.stage)
    torch.manual_seed(SEED + args.stage)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    L, _, _, _ = T.E.init_runtime()
    device = L.DEV

    run_dir = ROOT / (f"runs/e2mp_v5_spiking_335m_s{args.stage}_20261212")
    run_dir.mkdir(parents=True, exist_ok=True)

    model = V5.E2MPSpikingV5(dropout=DROPOUT, chk=args.chk).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if args.stage == 1:
        lr_max, lr_min, warmup, wd = 5.0e-4, 1.2e-4, 2000, 0.10
    else:
        lr_max, lr_min, warmup, wd = 1.2e-4, 1.0e-5, 300, 0.05

    opt = build_opt(model, lr_max, wd)
    lr_min_ratio = lr_min / lr_max

    def lr_fn(step):
        if step < warmup:
            return (step + 1) / float(warmup)
        prog = min(1.0, (step - warmup) / float(max(1, args.steps - warmup)))
        return lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    if args.dry_run:
        print(f"DRY RUN E2-MP Spiking v5: params={n_params:,} BS={bs} T={SEQ_LEN} GA={grad_accum} chk={args.chk}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        for s in range(3):
            ts = time.monotonic()
            opt.zero_grad(set_to_none=True)
            tot_ce = 0.0
            for _ in range(grad_accum):
                xb = torch.randint(0, 49152, (bs, SEQ_LEN), device=device)
                yb = torch.randint(0, 49152, (bs, SEQ_LEN), device=device)
                lg, srs = model.forward_seq(xb, use_bf16=True, return_aux=True)
                ce = F.cross_entropy(lg, yb.reshape(-1))
                hom = HOM_WEIGHT * sum((sr - HOM_TARGET).square() for sr in srs)
                ((ce + hom) / grad_accum).backward()
                tot_ce += ce.item() / grad_accum
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            torch.cuda.synchronize()
            dt = time.monotonic() - ts
            tps = (bs * SEQ_LEN * grad_accum) / dt
            print(f"  DRY STEP {s+1}: ce={tot_ce:.4f} dt={dt:.3f}s ({tps:,.0f} tok/s) peak_mem={torch.cuda.max_memory_allocated()/(1024**3):.2f}GB peak_res={torch.cuda.max_memory_reserved()/(1024**3):.2f}GB", flush=True)
        return

    mms = {
        "fw": np.memmap(V5_CACHE / "fineweb_edu_v5.bin", dtype=np.uint16, mode="r"),
        "fw_hq4": np.memmap(V5_CACHE / "fineweb_edu_hq4_v5.bin", dtype=np.uint16, mode="r"),
        "wiki": np.memmap(V5_CACHE / "wiki_en_v5.bin", dtype=np.uint16, mode="r"),
        "cosmo": np.memmap(V5_CACHE / "cosmopedia_v2_v5.bin", dtype=np.uint16, mode="r"),
        "math": np.memmap(V5_CACHE / "finemath_4plus_v5.bin", dtype=np.uint16, mode="r"),
    }
    local_data = torch.load(OLD_V4_CORPUS, map_location="cpu", weights_only=False)
    blind_edu = torch.load(OLD_BLIND_EDU, map_location="cpu", weights_only=False)
    corpus_meta = json.loads((V5_CACHE / "META.json").read_text())

    rng = random.Random(SEED + args.stage)
    start_step = 0
    curve = []
    best_edu_ce = 1e9
    best_wiki_ce = 1e9

    ckpt_resume = run_dir / "CHECKPOINT_latest.pt"
    if ckpt_resume.exists():
        ck = torch.load(ckpt_resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.setstate(ck["rng"])
        start_step = ck["step"]
        curve = ck["curve"]
        best_edu_ce = ck["best_edu_ce"]
        best_wiki_ce = ck["best_wiki_ce"]
        print(f"RESUMED V5 Stage {args.stage} from step {start_step}/{args.steps} (best_edu={best_edu_ce:.4f}, best_wiki={best_wiki_ce:.4f})", flush=True)
    else:
        if args.init_ckpt:
            ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ck0["model"] if "model" in ck0 else ck0)
            print(f"Loaded init weights from {args.init_ckpt}", flush=True)
        (run_dir / "PLAN.json").write_text(json.dumps({
            "version": f"e2mp_spiking_v5_335m_stage{args.stage}",
            "cfg": model.cfg_dict(),
            "trainable_params": n_params,
            "bs": bs, "seq_len": SEQ_LEN, "grad_accum": grad_accum, "chk": args.chk,
            "tokens_per_opt_step": bs * SEQ_LEN * grad_accum,
            "steps": args.steps,
            "total_tokens": args.steps * bs * SEQ_LEN * grad_accum,
            "lr_max": lr_max, "lr_min": lr_min, "warmup": warmup, "wd": wd,
            "corpus_meta": corpus_meta,
            "test_opened": False,
        }, indent=2))
        print(
            f"START E2-MP Spiking v5 Stage {args.stage}: params={n_params:,} "
            f"pool={corpus_meta.get('total_unique_tokens',0)/1e9:.2f}B | "
            f"STEPS={args.steps} ({args.steps*bs*SEQ_LEN*grad_accum/1e9:.2f}B tok) | "
            f"BS={bs} T={SEQ_LEN} GA={grad_accum} chk={args.chk} LR={lr_max:.1e}->{lr_min:.1e}",
            flush=True,
        )

    tok_per_step = bs * SEQ_LEN * grad_accum
    t_int = time.monotonic()
    last_eval_step = start_step

    for step_idx in range(start_step + 1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(grad_accum):
            x, y = sample_v5_batch(rng, mms, local_data, bs, SEQ_LEN, stage=args.stage)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits, srs = model.forward_seq(x, use_bf16=True, return_aux=True)
            ce_loss = F.cross_entropy(logits, y.reshape(-1))
            hom_loss = HOM_WEIGHT * sum((sr - HOM_TARGET).square() for sr in srs)
            ((ce_loss + hom_loss) / grad_accum).backward()
            loss_val += ce_loss.item() / grad_accum

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step_idx in (200, 1000, start_step + 20) or (step_idx % 1000 == 0 and step_idx % args.eval_every != 0):
            dt_now = time.monotonic() - t_int
            tps_now = (step_idx - last_eval_step) * tok_per_step / max(1e-6, dt_now)
            print(
                f"  V5-S{args.stage} step {step_idx:6d}/{args.steps} ({step_idx*tok_per_step/1e6:6.1f}M) | "
                f"train_ce={loss_val:.4f} | lr={sched.get_last_lr()[0]:.2e} | {tps_now:,.0f} tok/s | {(time.monotonic()-t0)/60:.1f}m",
                flush=True,
            )

        if step_idx == 1000 or step_idx % args.eval_every == 0 or step_idx == args.steps:
            dt_int = time.monotonic() - t_int
            tps = (step_idx - last_eval_step) * tok_per_step / max(1e-6, dt_int)
            last_eval_step = step_idx

            model.eval()
            e_res = V4T.eval_batched_arts(model, blind_edu, local_data["common_set"], device, seg_len=384)
            b_res = V4T.eval_batched_arts(model, local_data["blind_arts"], local_data["common_set"], device, seg_len=320)
            mh_res = V4T.eval_multihop_blind(model, local_data["blind_multihop"], device)
            sw_res = V4T.eval_swaps_batched(model, local_data["blind_arts"], device, n_use=30)
            fr_res = V4T.eval_free_and_probes(model, L, local_data["blind_arts"], local_data["train_check3"], local_data["common_set"], device)
            ood5 = V41.eval_ood_causal_5(model, L, device)

            el_m = (time.monotonic() - t0) / 60.0
            probes_str = " ".join(f"{p['target'].strip()}:#{p['rank']}" for p in fr_res["entity_probes"])
            print(
                f"V5-S{args.stage} {step_idx:6d}/{args.steps} ({step_idx*tok_per_step/1e6:7.1f}M, {tps:,.0f} tok/s, {el_m:6.1f}m) "
                f"eduCE={e_res['ce']:.4f}({e_res['top1']:.3f}) "
                f"blCE={b_res['ce']:.4f}({b_res['top1']:.3f}) "
                f"rep={b_res['rep_ce']:.3f}({b_res['rep_top1']:.3f}) "
                f"mhCE={mh_res['ans_ce']:.2f}(t1={mh_res['first_tok_top1']:.2f},em={mh_res['exact_match']:.2f}) "
                f"swM={sw_res['swM_1']:.2f}/{sw_res['swM_16']:.2f} "
                f"swC={sw_res['swC_1']:.2f}/{sw_res['swC_16']:.2f} "
                f"rep3={fr_res['greedy_rep3']:.3f} [{probes_str}]",
                flush=True,
            )

            curve.append({
                "step": step_idx,
                "tokens_seen": step_idx * tok_per_step,
                "lr": sched.get_last_lr()[0],
                "train_tok_per_sec": round(tps, 1),
                "elapsed_min": round(el_m, 2),
                "blind_edu60": e_res,
                "blind60": {**b_res, **sw_res},
                "blind_multihop": mh_res,
                "free": {k: v for k, v in fr_res.items() if k not in ("blind_samples", "train_samples")},
            })

            if e_res["ce"] < best_edu_ce:
                best_edu_ce = e_res["ce"]
                torch.save({"model": model.state_dict(), "cfg": model.cfg_dict(), "step": step_idx, "edu_ce": best_edu_ce}, run_dir / "MODEL_v5_best_edu.pt")
            if b_res["ce"] < best_wiki_ce:
                best_wiki_ce = b_res["ce"]
                torch.save({"model": model.state_dict(), "cfg": model.cfg_dict(), "step": step_idx, "wiki_ce": best_wiki_ce}, run_dir / "MODEL_v5_best_wiki.pt")

            torch.save({"model": model.state_dict(), "cfg": model.cfg_dict(), "step": step_idx}, run_dir / "MODEL_v5_latest.pt")
            torch.save({
                "model": model.state_dict(),
                "cfg": model.cfg_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng": rng.getstate(),
                "step": step_idx,
                "curve": curve,
                "best_edu_ce": best_edu_ce,
                "best_wiki_ce": best_wiki_ce,
            }, ckpt_resume)

            (run_dir / "RESULT.json").write_text(json.dumps({
                "status": "RUNNING" if step_idx < args.steps else "OK",
                "stage": args.stage,
                "elapsed_min": round(el_m, 2),
                "trainable_params": n_params,
                "cfg": model.cfg_dict(),
                "best_edu_ce": best_edu_ce,
                "best_wiki_ce": best_wiki_ce,
                "curve": curve,
                "latest_blind_samples": fr_res.get("blind_samples", []),
                "latest_ood5_samples": ood5,
                "latest_entity_probes": fr_res.get("entity_probes", []),
            }, indent=2))
            t_int = time.monotonic()

    print(f"E2-MP SPIKING V5 STAGE {args.stage} ALL DONE in {(time.monotonic()-t0)/3600:.2f} hr (best_edu={best_edu_ce:.4f}, best_wiki={best_wiki_ce:.4f})", flush=True)


if __name__ == "__main__":
    main()
