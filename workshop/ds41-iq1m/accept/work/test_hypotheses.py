#!/usr/bin/env python3
"""Test 3 high-upside structural hypotheses on all 16 real IQ1_S captures:
  H1: Cached-Base Draft Recycling (zero-body Markov re-conditioning on base[a, e..4] after emitting e tokens!)
  H2: Markov bias scaling (base + beta * markov) and prompt/history n-gram logit bias (100% lossless!)
  H3: Per-prompt breakdown, step-time sensitivity (V[2..5] linear vs convex vs jump), and target-margin pre-draft skip.
"""
import gc, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

R = Path('/srv/dev/projects/ds41-iq1m')
O = Path('/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41')
sys.path[:0] = [str(R / 'iq1s/src/tools'), str(O)]
from ram_t1_weights import Weights
import dspark_ref as ref

torch.set_num_threads(6)
torch.set_grad_enabled(False)

CACHE = R / 'accept/work/cache'
PROSE = [f'prose{i}' for i in range(1, 7)]
CODE  = [f'code{i}'  for i in range(1, 7)]
THINK = ['prose1t', 'prose2t', 'code1t', 'code2t']


def main():
    traces = torch.load(CACHE / 'all16_traces.pt', weights_only=False)
    W = Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s', str(R / 'iq1s/work/cpu/decode.so'))
    ck = ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
    nw = ck.get('mtp.2.norm.weight').float()
    me = ck.get('mtp.2.markov_head.embed.weight').float()
    mh = ck.get('mtp.2.markov_head.head.weight').float()
    cw = ck.get('mtp.2.confidence_head.proj.weight').float()

    # Test H1 (Cached-Base Recycling) and H2 (Markov beta scaling) on all 6 prose + 6 code prompts!
    # Process in groups of 4 to keep RAM < 2 GB.
    all_names = PROSE + CODE + THINK
    h1_stats = {e: {'prose_hit': [], 'prose_fresh': [], 'prose_acc': [], 'code_hit': [], 'code_fresh': [], 'code_acc': [],
                    'prose_miss_hit': [], 'prose_miss_fresh': [], 'prose_miss_acc': []} for e in (1, 2, 3, 4)}
    h2_betas = [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4]
    h2_acc = {b: {'prose': [], 'code': []} for b in h2_betas}

    # Also save recycled predictions for exact sequential simulation!
    # For each prompt & anchor i, for lag e in {1, 2, 3, 4} (using xraw from i-e, slots e..4):
    # rec_id[e][i, 0..4-e], rec_conf[e][i, 0..4-e], rec_p1[e][i, 0..4-e]
    recycle_cache = {}

    for g0 in range(0, len(all_names), 4):
        grp = all_names[g0:g0 + 4]
        raws = [torch.from_numpy(np.load(CACHE / f'{name}_xraw.npy')) for name in grp]
        norms = [ref.rms(r.view(-1, 5120), nw, 1e-20) for r in raws]
        xn_cat = torch.cat(norms, 0)
        base_cat = torch.empty(len(xn_cat), 129280, dtype=torch.float32)
        for i in range(0, 129280, 8192):
            m = min(8192, 129280 - i)
            base_cat[:, i:i + m] = F.linear(xn_cat, W.read('output.weight', i, m))
        del norms, xn_cat

        off = 0
        for idx, name in enumerate(grp):
            tr = traces[name]
            ids = torch.from_numpy(tr['ids']).long()
            a = torch.from_numpy(tr['a']).long()
            A = len(a)
            raw = raws[idx]  # [A, 5, 5120]
            base = base_cat[off:off + A * 5].view(A, 5, 129280)
            off += A * 5
            is_prose = name in PROSE
            is_code = name in CODE
            bucket = 'prose' if is_prose else ('code' if is_code else None)

            truth = ids[a[:, None] + torch.arange(1, 6)]  # [A, 5]
            fresh_ids = torch.from_numpy(tr['lin_id'][:, :, 0]).long()
            fresh_ok0 = (fresh_ids[:, 0] == truth[:, 0]).float()

            # --- H2: Test Markov scaling beta on linear chain ---
            if bucket is not None:
                for beta in h2_betas:
                    prev = ids[a]
                    preds = []
                    for j in range(5):
                        sc = base[:, j] + (beta * me[prev]) @ mh.T
                        prev = sc.argmax(-1)
                        preds.append(prev)
                    preds = torch.stack(preds, 1)
                    ok = (preds == truth).long().cumprod(1)
                    h2_acc[beta][bucket].append(1.0 + ok.sum(1).float().mean().item())

            # --- H1: Cached-Base Draft Recycling at lags e = 1, 2, 3, 4 ---
            # At position i >= e, suppose the last DSpark body ran at position i - e!
            # We ALREADY have base[i - e, e..4] and raw[i - e, e..4] in VRAM!
            # We condition on the TRUE current anchor ids[a[i]] via Markov head ONLY!
            rec_data = {}
            for e in (1, 2, 3, 4):
                rem = 5 - e  # number of reusable slots: 4, 3, 2, 1
                src_base = base[:-e, e:]   # [A-e, rem, 129280]
                src_raw  = raw[:-e, e:]    # [A-e, rem, 5120]
                cur_anc  = ids[a[e:]]      # [A-e]
                cur_truth = truth[e:, :rem] # [A-e, rem]
                prev = cur_anc.clone()
                r_ids = torch.empty(A - e, rem, dtype=torch.int32)
                r_cf  = torch.empty(A - e, rem, dtype=torch.float32)
                r_p1  = torch.empty(A - e, rem, dtype=torch.float32)
                r_mrg = torch.empty(A - e, rem, dtype=torch.float32)
                for j in range(rem):
                    em = me[prev]
                    cf = torch.sigmoid(torch.cat([src_raw[:, j], em], -1) @ cw.T).flatten()
                    sc = src_base[:, j] + em @ mh.T
                    tv, ti = sc.topk(2, dim=-1)
                    lse = torch.logsumexp(sc, dim=-1)
                    r_ids[:, j] = ti[:, 0].int()
                    r_cf[:, j] = cf
                    r_p1[:, j] = torch.exp(tv[:, 0] - lse)
                    r_mrg[:, j] = tv[:, 0] - tv[:, 1]
                    prev = ti[:, 0]
                rec_data[e] = dict(ids=r_ids.numpy(), conf=r_cf.numpy(), p1=r_p1.numpy(), margin=r_mrg.numpy())

                ok_rec = (r_ids.long() == cur_truth).long().cumprod(1)
                if bucket is not None:
                    h1_stats[e][f'{bucket}_hit'].append(ok_rec[:, 0].float().mean().item())
                    h1_stats[e][f'{bucket}_fresh'].append(fresh_ok0[e:].mean().item())
                    h1_stats[e][f'{bucket}_acc'].append(1.0 + ok_rec.sum(1).float().mean().item())
                    if is_prose:
                        # Specifically when previous step (at i-e) MISSED at slot 0!
                        prev_miss = (fresh_ok0[:-e] < 0.5)
                        if prev_miss.any():
                            h1_stats[e]['prose_miss_hit'].append(ok_rec[prev_miss, 0].float().mean().item())
                            h1_stats[e]['prose_miss_fresh'].append(fresh_ok0[e:][prev_miss].mean().item())
                            h1_stats[e]['prose_miss_acc'].append(1.0 + ok_rec[prev_miss].sum(1).float().mean().item())
            recycle_cache[name] = rec_data
        del base_cat, raws
        gc.collect()

    torch.save(recycle_cache, CACHE / 'all16_recycle.pt')

    print("=== H1: CACHED-BASE DRAFT RECYCLING (ZERO BODY / ZERO OUTPUT.WEIGHT!) ===")
    print(f"{'lag e':6s} {'rem':4s} | {'PROSE rec_hit0 vs fresh0':26s} {'rec_tok/st':11s} | {'PROSE after-miss rec vs fresh':30s} {'acc':6s} | {'CODE rec_hit0 vs fresh0':24s} {'rec_t/s':8s}")
    for e in (1, 2, 3, 4):
        s = h1_stats[e]
        print(f"e={e:<4d} {5-e:<4d} | {np.mean(s['prose_hit']):.3f} vs {np.mean(s['prose_fresh']):.3f} ({np.mean(s['prose_hit'])-np.mean(s['prose_fresh']):+.3f})  "
              f"{np.mean(s['prose_acc']):.3f}       | {np.mean(s['prose_miss_hit']):.3f} vs {np.mean(s['prose_miss_fresh']):.3f} ({np.mean(s['prose_miss_hit'])-np.mean(s['prose_miss_fresh']):+.3f})       "
              f"{np.mean(s['prose_miss_acc']):.3f}  | {np.mean(s['code_hit']):.3f} vs {np.mean(s['code_fresh']):.3f} ({np.mean(s['code_hit'])-np.mean(s['code_fresh']):+.3f})   {np.mean(s['code_acc']):.3f}")

    print("\n=== H2: MARKOV BIAS SCALING (base + beta * markov_bias) ===")
    for b in h2_betas:
        print(f"  beta={b:.1f}: PROSE unif_lin5 = {np.mean(h2_acc[b]['prose']):.4f} | CODE unif_lin5 = {np.mean(h2_acc[b]['code']):.4f}")


if __name__ == '__main__':
    main()
