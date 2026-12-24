"""E2-MP Spiking v4 Production Training Script (~149.5M Pure Hard-Spiking + 3-Bank Delta-Rule M).

Features:
  - 8 x 1024 hard 0/1 ALIF cortical-column cortex (8,192 spiking neurons, whole-sequence Triton scan)
  - 3-bank multi-timescale Delta-Rule Hebbian fast-weight synaptic memory (98,304 fast synapses, Triton scan)
  - Persistent causal M_topic + direct lexical z_copy + 8 x SwiGLU(1024->2816) + weight-tied 1024d emb
  - Multi-source clean corpus (19.4k full Wikipedia articles + HotpotQA multi-hop RC + NQ/TriviaQA factual QA)
  - BS=16, SEQ_LEN=1024 (16,384 tok/step, ~14,100 tok/s on GB10 -> ~50M tok/hr!)
  - Ultra-fast batched evaluation (~15s/checkpoint) including BLIND60, TRAIN_EVAL20, BLIND_MULTIHOP,
    causal swM/swC swaps, raw prefix/gold/raw samples, and unseen relational entity probes.
  - Full crash-resumable CHECKPOINT_latest.pt + MODEL_v4_best_blind.pt + MODEL_v4_best_train.pt.
"""
import argparse, json, math, os, random, sys, time, traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, '.')
import train_e2mp_clean1m as T
import e2mp_v4_model as V4

RUN = T.P / 'runs/e2mp_v4_spiking_150m_20261209'
CORPUS_V4 = T.P / 'runs/e2mp_v4_corpus_cache_20261209/corpus_v4.pt'
SEED = 2026120901

BS = 16
SEQ_LEN = 1024
LR_MAX = 4.5e-4
LR_MIN_RATIO = 0.05
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.08
DROPOUT = 0.08
HOM_WEIGHT = 0.10
HOM_TARGET = 0.15


def sample_span(rng, toks_arr, offs_arr, seq_len):
    n_docs = len(offs_arr) - 1
    di = rng.randrange(n_docs)
    s0, s1 = int(offs_arr[di]), int(offs_arr[di + 1])
    dlen = s1 - s0
    if dlen >= seq_len + 1:
        st = rng.randint(s0, s1 - seq_len - 1)
        seg = toks_arr[st:st + seq_len + 1].tolist()
    else:
        seg = toks_arr[s0:s1].tolist()
        while len(seg) < seq_len + 1:
            dj = rng.randrange(n_docs)
            a, b = int(offs_arr[dj]), int(offs_arr[dj + 1])
            need = seq_len + 1 - len(seg)
            seg.extend(toks_arr[a:min(b, a + need)].tolist())
        seg = seg[:seq_len + 1]
    return seg


def sample_mixed_batch(rng, data, bs, seq_len):
    """72% Full Wikipedia + 20% HotpotQA Multi-Hop RC + 8% NQ/TriviaQA Factual QA."""
    xs, ys = [], []
    wt, wo = data['wiki_toks'], data['wiki_offs']
    ht, ho = data['hp_toks'], data['hp_offs']
    qt, qo = data['qa_toks'], data['qa_offs']
    for _ in range(bs):
        u = rng.random()
        if u < 0.72:
            seg = sample_span(rng, wt, wo, seq_len)
        elif u < 0.92:
            seg = sample_span(rng, ht, ho, seq_len)
        else:
            seg = sample_span(rng, qt, qo, seq_len)
        xs.append(seg[:-1])
        ys.append(seg[1:])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def eval_batched_arts(model, arts, common_set, device, seg_len=320):
    """Ultra-fast batched evaluation of CE, top1, e/m/l, rep_ce, rep_top1, and 8-layer spike rates."""
    model.eval()
    xs, ys = [], []
    for _, _, toks in arts:
        seg = toks[:seg_len]
        if len(seg) < seg_len:
            seg = seg + [0] * (seg_len - len(seg))
        xs.append([0] + seg[:-1])
        ys.append(seg)
    x = torch.tensor(xs, dtype=torch.long, device=device)
    y = torch.tensor(ys, dtype=torch.long, device=device)

    all_nll, all_hit, e_nll, m_nll, l_nll = [], [], [], [], []
    rep_nll, rep_hit = [], []
    sr_sum = None
    n_chunks = 0

    for i0 in range(0, len(arts), 20):
        xb = x[i0:i0 + 20]
        yb = y[i0:i0 + 20]
        B_c = xb.shape[0]
        logits, srs = model.forward_seq(xb, use_bf16=True, return_aux=True)
        logits = logits.view(B_c, seg_len, -1)
        if sr_sum is None:
            sr_sum = [float(s.item()) for s in srs]
        else:
            for k in range(len(srs)):
                sr_sum[k] += float(srs[k].item())
        n_chunks += 1

        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction='none').view(B_c, seg_len)
        hit = (logits.argmax(-1) == yb).float()
        for b in range(B_c):
            yb_row = yb[b]
            mask = (yb_row != 0)
            all_nll.extend(nll[b][mask].cpu().tolist())
            all_hit.extend(hit[b][mask].cpu().tolist())
            m_e = mask.clone(); m_e[64:] = False
            m_m = mask.clone(); m_m[:64] = False; m_m[192:] = False
            m_l = mask.clone(); m_l[:192] = False
            e_nll.extend(nll[b][m_e].cpu().tolist())
            m_nll.extend(nll[b][m_m].cpu().tolist())
            l_nll.extend(nll[b][m_l].cpu().tolist())

            seg_list = yb_row.cpu().tolist()
            seen = {}
            for pos, tid in enumerate(seg_list):
                if tid == 0 or tid in common_set:
                    continue
                if tid in seen and pos - seen[tid] >= 16:
                    rep_nll.append(float(nll[b, pos].item()))
                    rep_hit.append(float(hit[b, pos].item()))
                if tid not in seen:
                    seen[tid] = pos

    return {
        'ce': float(np.mean(all_nll)),
        'top1': float(np.mean(all_hit)),
        'early_ce': float(np.mean(e_nll)),
        'mid_ce': float(np.mean(m_nll)),
        'late_ce': float(np.mean(l_nll)),
        'rep_ce': float(np.mean(rep_nll)),
        'rep_top1': float(np.mean(rep_hit)),
        'spk': [round(s / n_chunks, 3) for s in sr_sum],
    }


@torch.no_grad()
def eval_multihop_blind(model, multihop_items, device):
    """Evaluate exact answer CE and first-token Top-1 on 200 held-out HotpotQA multi-hop passages."""
    model.eval()
    ans_nlls, first_hits, exact_hits = [], [], []
    # Group by batch of 16 padded to max len in batch
    for i0 in range(0, len(multihop_items), 16):
        batch = multihop_items[i0:i0 + 16]
        seqs = [it['prompt_ids'] + it['answer_ids'] for it in batch]
        mlen = max(len(s) for s in seqs)
        x_in = torch.zeros((len(batch), mlen), dtype=torch.long, device=device)
        y_tg = torch.zeros((len(batch), mlen), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            x_in[bi, :len(s)] = torch.tensor([0] + s[:-1], dtype=torch.long)
            y_tg[bi, :len(s)] = torch.tensor(s, dtype=torch.long)
        logits = model.forward_seq(x_in, use_bf16=True).view(len(batch), mlen, -1)
        for bi, it in enumerate(batch):
            p_len = len(it['prompt_ids'])
            a_len = len(it['answer_ids'])
            z_ans = logits[bi, p_len:p_len + a_len]
            y_ans = y_tg[bi, p_len:p_len + a_len]
            nll = F.cross_entropy(z_ans, y_ans, reduction='none')
            preds = z_ans.argmax(-1)
            ans_nlls.extend(nll.cpu().tolist())
            first_hits.append(float((preds[0] == y_ans[0]).item()))
            exact_hits.append(float((preds == y_ans).all().item()))
    return {
        'n': len(multihop_items),
        'ans_ce': float(np.mean(ans_nlls)),
        'first_tok_top1': float(np.mean(first_hits)),
        'exact_match': float(np.mean(exact_hits)),
    }


def _clone_st(st):
    alif_sts, mem_sts, tn, td = st
    return (
        [tuple(z.clone() for z in a) for a in alif_sts],
        [(m[0].clone(), m[1].clone()) for m in mem_sts],
        tn.clone(), td.clone(),
    )


@torch.no_grad()
def eval_swaps_batched(model, blind_arts, device, n_use=30):
    """Batched BS=30 causal swap of (1) all 3 Delta-Rule M banks + M_topic, and (2) all 8 ALIF layers at t=160."""
    model.eval()
    arts = blind_arts[:n_use]
    xs = torch.tensor([[0] + a[2][:175] for a in arts], dtype=torch.long, device=device)
    ys = torch.tensor([a[2][:176] for a in arts], dtype=torch.long, device=device)

    st = model.init_state(n_use, device)
    for t in range(160):
        st, _, _ = model.step_infer(st, xs[:, t])
    st160 = _clone_st(st)

    # True 16-step trajectory t=160..175
    st_t = _clone_st(st160)
    z_true = []
    for k in range(16):
        st_t, z, _ = model.step_infer(st_t, xs[:, 160 + k])
        z_true.append(z)
    z_true = torch.stack(z_true, dim=1)
    nll_true = F.cross_entropy(z_true.reshape(-1, z_true.size(-1)), ys[:, 160:176].reshape(-1), reduction='none').view(n_use, 16)

    perm = torch.roll(torch.arange(n_use, device=device), shifts=n_use // 2)
    alif_s, mem_s, tn, td = st160

    # Swap M (3 Delta-Rule banks + M_topic), keep 8 ALIF layers intact
    mem_sw = [(m[0][perm].clone(), m[1][perm].clone()) for m in mem_s]
    st_m = ([tuple(z.clone() for z in a) for a in alif_s], mem_sw, tn[perm].clone(), td[perm].clone())
    z_m = []
    for k in range(16):
        st_m, z, _ = model.step_infer(st_m, xs[:, 160 + k])
        z_m.append(z)
    z_m = torch.stack(z_m, dim=1)
    nll_m = F.cross_entropy(z_m.reshape(-1, z_m.size(-1)), ys[:, 160:176].reshape(-1), reduction='none').view(n_use, 16)

    # Swap 8 ALIF layers, keep M & M_topic intact
    alif_sw = [tuple(z[perm].clone() for z in a) for a in alif_s]
    st_c = (alif_sw, [(m[0].clone(), m[1].clone()) for m in mem_s], tn.clone(), td.clone())
    z_c = []
    for k in range(16):
        st_c, z, _ = model.step_infer(st_c, xs[:, 160 + k])
        z_c.append(z)
    z_c = torch.stack(z_c, dim=1)
    nll_c = F.cross_entropy(z_c.reshape(-1, z_c.size(-1)), ys[:, 160:176].reshape(-1), reduction='none').view(n_use, 16)

    return {
        'swM_1': float((nll_m[:, 0] - nll_true[:, 0]).mean().item()),
        'swM_16': float((nll_m - nll_true).mean().item()),
        'swC_1': float((nll_c[:, 0] - nll_true[:, 0]).mean().item()),
        'swC_16': float((nll_c - nll_true).mean().item()),
    }


@torch.no_grad()
def eval_free_and_probes(model, L, blind_arts, train_check3, common_set, device):
    model.eval()
    # Batched greedy + top-p generation on BLIND60[:16] (super fast!)
    n_b = 16
    prefs = [a[2][:256] for a in blind_arts[:n_b]]
    refs = [a[2][256:320] for a in blind_arts[:n_b]]
    x_p = torch.tensor(prefs, dtype=torch.long, device=device)

    st0 = model.init_state(n_b, device)
    for t in range(255):
        st0, _, _ = model.step_infer(st0, x_p[:, t])

    # Greedy 64
    st = _clone_st(st0); cur = x_p[:, 255]
    gen_g = [[] for _ in range(n_b)]
    for _ in range(64):
        st, z, _ = model.step_infer(st, cur)
        nxt = z.argmax(-1)
        for bi in range(n_b):
            gen_g[bi].append(int(nxt[bi].item()))
        cur = nxt

    # Top-p 0.9, temp 0.72, rep_pen 1.15
    torch.manual_seed(123)
    st = _clone_st(st0); cur = x_p[:, 255]
    gen_s = [[] for _ in range(n_b)]
    recs = [list(p[-64:]) for p in prefs]
    for _ in range(64):
        st, z, _ = model.step_infer(st, cur)
        nxts = []
        for bi in range(n_b):
            lg = z[bi].clone()
            for tid in set(recs[bi][-64:]):
                if lg[tid] > 0: lg[tid] /= 1.15
                else: lg[tid] *= 1.15
            probs = torch.softmax(lg / 0.72, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            keep = torch.cumsum(sp, dim=-1) <= 0.90; keep[0] = True
            sp = sp * keep.float(); sp = sp / sp.sum()
            ni = int(si[torch.multinomial(sp, 1).item()].item())
            nxts.append(ni); gen_s[bi].append(ni); recs[bi].append(ni)
        cur = torch.tensor(nxts, dtype=torch.long, device=device)

    rep3_g, rare_rec, jacc = [], [], []
    blind_samples = []
    for bi in range(n_b):
        tris = [tuple(gen_g[bi][i:i + 3]) for i in range(62)]
        rep3_g.append(1.0 - len(set(tris)) / max(1, len(tris)))
        lr = {t for t in prefs[bi][:-8] if t not in common_set}
        gr = {t for t in gen_s[bi] if t not in common_set}
        rr = {t for t in refs[bi] if t not in common_set}
        rare_rec.append(len(lr & gr))
        u = gr | rr
        jacc.append(len(gr & rr) / len(u) if u else 0.0)
        if bi < 6:
            blind_samples.append({
                'title': blind_arts[bi][1],
                'prefix': L.TOK.decode(prefs[bi][-28:]),
                'gold': L.TOK.decode(refs[bi]),
                'raw_greedy': L.TOK.decode(gen_g[bi], skip_special_tokens=False),
                'raw_top_p': L.TOK.decode(gen_s[bi], skip_special_tokens=False),
            })

    # Batched in-train 3-article factual check
    tp = [a[2][:256] for a in train_check3]
    tr = [a[2][256:320] for a in train_check3]
    xt = torch.tensor(tp, dtype=torch.long, device=device)
    stt = model.init_state(3, device)
    for t in range(255):
        stt, _, _ = model.step_infer(stt, xt[:, t])
    cur = xt[:, 255]; tg = [[] for _ in range(3)]
    for _ in range(64):
        stt, z, _ = model.step_infer(stt, cur)
        nxt = z.argmax(-1)
        for bi in range(3): tg[bi].append(int(nxt[bi].item()))
        cur = nxt
    train_samples = [
        {'title': train_check3[bi][1], 'prefix': L.TOK.decode(tp[bi][-28:]),
         'gold': L.TOK.decode(tr[bi]), 'raw_greedy': L.TOK.decode(tg[bi], skip_special_tokens=False)}
        for bi in range(3)
    ]

    # Unseen relational entity-recall probes
    probes = [
        ("Elena->Reykjavik",
         "Dr. Elena Vance is a marine biologist born in Reykjavik who studies deep sea hydrothermal vents. "
         "During the autumn of 2018, heavy storms delayed several research vessels across the northern Atlantic, "
         "forcing multiple coastal laboratories to revise their winter schedules and repair damaged sonar arrays. "
         "Local weather stations recorded unusually strong winds throughout November and December before conditions finally calmed. "
         "In her keynote speech, Elena Vance explained that she was born in", " Reykjavik"),
        ("Marcus->Kyoto",
         "Marcus Chen works as an architect in Kyoto, while Sofia Morales works as a violinist in Lisbon. "
         "Earlier this year, an international conference on urban design and classical music brought hundreds of visitors "
         "from Europe and Asia to discuss historic preservation, public acoustics, and sustainable building materials. "
         "Reporters interviewed both guests after the opening panel. According to the program, Marcus Chen lives in", " Kyoto"),
        ("Sofia->Lisbon",
         "Marcus Chen works as an architect in Kyoto, while Sofia Morales works as a violinist in Lisbon. "
         "Earlier this year, an international conference on urban design and classical music brought hundreds of visitors "
         "from Europe and Asia to discuss historic preservation, public acoustics, and sustainable building materials. "
         "Reporters interviewed both guests after the opening panel. According to the program, Sofia Morales lives in", " Lisbon"),
    ]
    probe_res = []
    for name, prompt, target_str in probes:
        ids = L.TOK.encode(prompt)
        tid_target = L.TOK.encode(target_str)[0]
        x1 = torch.tensor([ids], dtype=torch.long, device=device)
        z_last = model.forward_seq(x1, use_bf16=False)[-1]
        probs = torch.softmax(z_last, dim=-1)
        p_t = float(probs[tid_target].item())
        rank = int((probs > probs[tid_target]).sum().item()) + 1
        top3 = [(L.TOK.decode([int(i)]), round(float(v), 4)) for v, i in zip(*torch.topk(probs, 3))]
        probe_res.append({'name': name, 'target': target_str, 'rank': rank, 'prob': round(p_t, 5), 'top3': top3})

    return {
        'greedy_rep3': float(np.mean(rep3_g)),
        'top_p_rare_rec': float(np.mean(rare_rec)),
        'top_p_jacc': float(np.mean(jacc)),
        'blind_samples': blind_samples,
        'train_samples': train_samples,
        'entity_probes': probe_res,
    }


def build_opt(model):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or 'ln' in n or 'bias' in n or 'emb' in n or 'logit' in n or 'theta' in n or 'beta' in n or 'scale' in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([
        {'params': decay, 'weight_decay': WEIGHT_DECAY},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=LR_MAX, betas=(0.9, 0.95), eps=1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=36000)       # 36k * 16 * 1024 = 589.8M tok (~12h)
    ap.add_argument('--eval-every', type=int, default=1500) # every 24.6M tok (~29 min)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    t0 = time.monotonic()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    L, _, _, _ = T.E.init_runtime()
    device = L.DEV

    data = torch.load(CORPUS_V4, map_location='cpu', weights_only=False)
    meta = data['meta']
    tot_corpus_toks = meta['total_train_tokens']

    model = V4.E2MPSpikingV4(dropout=DROPOUT).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_backbone = n_params - model.emb.weight.numel() - model.out_bias.numel()
    opt = build_opt(model)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / float(WARMUP_STEPS) if s < WARMUP_STEPS
        else LR_MIN_RATIO + (1.0 - LR_MIN_RATIO) * 0.5 * (1.0 + math.cos(math.pi * (s - WARMUP_STEPS) / max(1, args.steps - WARMUP_STEPS)))
    )

    if args.dry_run:
        rng = random.Random(SEED)
        print(f"DRY V4: params={n_params:,} (backbone+3M={n_backbone:,}) corpus={tot_corpus_toks/1e6:.2f}M tok", flush=True)
        model.train()
        for s in range(3):
            x, y = sample_mixed_batch(rng, data, BS, SEQ_LEN)
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            ts = time.monotonic()
            opt.zero_grad(set_to_none=True)
            logits, srs = model.forward_seq(x, use_bf16=True, return_aux=True)
            ce = F.cross_entropy(logits, y.reshape(-1))
            hom = HOM_WEIGHT * sum((sr - HOM_TARGET).square() for sr in srs)
            (ce + hom).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            torch.cuda.synchronize()
            dt = time.monotonic() - ts
            print(f"  DRY STEP {s+1}: ce={ce.item():.4f} dt={dt:.3f}s ({BS*SEQ_LEN/dt:,.0f} tok/s) spk={[round(u.item(),2) for u in srs]}", flush=True)
        # Benchmark full fast eval!
        te = time.monotonic()
        tr = eval_batched_arts(model, data['train_eval20'], data['common_set'], device)
        bl = eval_batched_arts(model, data['blind_arts'], data['common_set'], device)
        mh = eval_multihop_blind(model, data['blind_multihop'], device)
        sw = eval_swaps_batched(model, data['blind_arts'], device)
        fr = eval_free_and_probes(model, L, data['blind_arts'], data['train_check3'], data['common_set'], device)
        print(f"  DRY EVAL DONE in {time.monotonic()-te:.1f}s! blCE={bl['ce']:.3f} mhCE={mh['ans_ce']:.3f} swM={sw['swM_1']:.2f}/{sw['swM_16']:.2f} swC={sw['swC_1']:.2f}/{sw['swC_16']:.2f}", flush=True)
        return

    RUN.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    start_step = 0
    curve = []
    best_blind_ce = 1e9
    best_train_ce = 1e9

    ckpt_resume = RUN / 'CHECKPOINT_latest.pt'
    if ckpt_resume.exists():
        ck = torch.load(ckpt_resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        rng.setstate(ck['rng'])
        start_step = ck['step']
        curve = ck['curve']
        best_blind_ce = ck['best_blind_ce']
        best_train_ce = ck['best_train_ce']
        print(f"RESUMED V4 from step {start_step}/{args.steps} (best_blind={best_blind_ce:.4f})", flush=True)
    else:
        (RUN / 'PLAN.json').write_text(json.dumps({
            'step': 'e2mp_spiking_v4_150m',
            'trainable_params': n_params,
            'backbone_and_3m_params': n_backbone,
            'bs': BS, 'seq_len': SEQ_LEN, 'steps': args.steps,
            'total_tokens': args.steps * BS * SEQ_LEN,
            'eval_every': args.eval_every,
            'corpus_meta': meta,
            'mix': '72% Wiki19.4k + 20% HotpotQA-MultiHop + 8% NQ/TriviaQA',
            'arch': '8x1024 ALIF cortical columns (Triton scan) + 8xSwiGLU(2816) + 3-bank Delta-Rule Hebbian M (Triton scan) + M_topic + z_copy + tied 1024d emb',
            'test_opened': False,
        }, indent=2))
        print(
            f"START E2-MP Spiking v4: params={n_params:,} (backbone+3M={n_backbone:,}) "
            f"BS={BS} T={SEQ_LEN} STEPS={args.steps} ({args.steps*BS*SEQ_LEN/1e6:.1f}M tok, "
            f"corpus={tot_corpus_toks/1e6:.1f}M unique tok)",
            flush=True,
        )

    t_int = time.monotonic()
    last_eval_step = start_step
    for step_idx in range(start_step + 1, args.steps + 1):
        model.train()
        x, y = sample_mixed_batch(rng, data, BS, SEQ_LEN)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        logits, srs = model.forward_seq(x, use_bf16=True, return_aux=True)
        ce_loss = F.cross_entropy(logits, y.reshape(-1))
        hom_loss = HOM_WEIGHT * sum((sr - HOM_TARGET).square() for sr in srs)
        (ce_loss + hom_loss).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step_idx == 400 or step_idx % args.eval_every == 0 or step_idx == args.steps:
            dt_int = time.monotonic() - t_int
            steps_done = max(1, step_idx - last_eval_step)
            tok_s = (steps_done * BS * SEQ_LEN) / max(1e-3, dt_int)
            toks_seen = step_idx * BS * SEQ_LEN

            tr_res = eval_batched_arts(model, data['train_eval20'], data['common_set'], device)
            bl_res = eval_batched_arts(model, data['blind_arts'], data['common_set'], device)
            mh_res = eval_multihop_blind(model, data['blind_multihop'], device)
            sw_res = eval_swaps_batched(model, data['blind_arts'], device)
            fr_res = eval_free_and_probes(model, L, data['blind_arts'], data['train_check3'], data['common_set'], device)

            probes_str = " ".join(f"{p['name'].split('->')[1]}:#{p['rank']}" for p in fr_res['entity_probes'])
            rec = {
                'step': step_idx,
                'tokens_seen': toks_seen,
                'epochs': round(toks_seen / float(tot_corpus_toks), 2),
                'lr': round(sched.get_last_lr()[0], 7),
                'train_tok_per_sec': round(tok_s, 1),
                'elapsed_min': round((time.monotonic() - t0) / 60.0, 1),
                'train_eval20': tr_res,
                'blind60': {**bl_res, **sw_res},
                'blind_multihop': mh_res,
                'free': {k: v for k, v in fr_res.items() if k not in ('blind_samples', 'train_samples')},
            }
            curve.append(rec)
            print(
                f"V4 {step_idx:5d}/{args.steps} ({toks_seen/1e6:5.1f}M={rec['epochs']:.2f}ep, {tok_s:6,.0f} tok/s, {rec['elapsed_min']:5.1f}m) "
                f"trCE={tr_res['ce']:.3f}({tr_res['top1']:.3f}) "
                f"blCE={bl_res['ce']:.4f}({bl_res['top1']:.3f}) e/m/l={bl_res['early_ce']:.3f}/{bl_res['mid_ce']:.3f}/{bl_res['late_ce']:.3f} "
                f"rep={bl_res['rep_ce']:.3f}({bl_res['rep_top1']:.3f}) "
                f"mhCE={mh_res['ans_ce']:.2f}(t1={mh_res['first_tok_top1']:.2f},em={mh_res['exact_match']:.2f}) "
                f"swM={sw_res['swM_1']:.2f}/{sw_res['swM_16']:.2f} swC={sw_res['swC_1']:.2f}/{sw_res['swC_16']:.2f} "
                f"rep3={fr_res['greedy_rep3']:.3f} [{probes_str}]",
                flush=True,
            )

            if bl_res['ce'] < best_blind_ce:
                best_blind_ce = bl_res['ce']
                torch.save(model.state_dict(), RUN / 'MODEL_v4_best_blind.pt')
            if tr_res['ce'] < best_train_ce:
                best_train_ce = tr_res['ce']
                torch.save(model.state_dict(), RUN / 'MODEL_v4_best_train.pt')

            torch.save(model.state_dict(), RUN / 'MODEL_v4_latest.pt')
            torch.save({
                'step': step_idx, 'model': model.state_dict(), 'opt': opt.state_dict(),
                'sched': sched.state_dict(), 'rng': rng.getstate(), 'curve': curve,
                'best_blind_ce': best_blind_ce, 'best_train_ce': best_train_ce,
            }, ckpt_resume)

            (RUN / 'RESULT.json').write_text(json.dumps({
                'status': 'RUNNING' if step_idx < args.steps else 'OK',
                'elapsed_min': round((time.monotonic() - t0) / 60.0, 1),
                'trainable_params': n_params,
                'best_blind_ce': best_blind_ce,
                'best_train_ce': best_train_ce,
                'curve': curve,
                'latest_blind_samples': fr_res['blind_samples'],
                'latest_train_samples': fr_res['train_samples'],
                'latest_entity_probes': fr_res['entity_probes'],
            }, indent=2, ensure_ascii=False))
            t_int = time.monotonic()
            last_eval_step = step_idx

    print(f"E2-MP SPIKING V4 ALL DONE in {(time.monotonic()-t0)/3600:.2f} hr (best_blind={best_blind_ce:.4f}, best_train={best_train_ce:.4f})", flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
