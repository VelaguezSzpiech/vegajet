#!/usr/bin/env python3
"""Explore brand-new Cycle 3 structural acceptance ideas on all 16 real IQ1_S captures:
1. Joint Viterbi / Lookahead-1 / Marginalized Markov decoding on DSpark's 5-row base logits + Markov head!
   (Can base[1] + bias(t0, t1) CORRECT slot-0 mistakes and boost slot-0 & full-chain acceptance?!)
2. Markov bias scaling alpha * bias(t_{j-1}, t_j) (does alpha != 1.0 raise prose/code acceptance?!)
3. Exact optimal 6-node rooted subtree DP (vs greedy node-by-node) + Suffix-in-Tree!
4. Zero-cost Tail Reuse when policy stopped early (k < 5), all k accepted, AND bonus token == draft[k]!
5. Draft-budget / Target-M1-vs-M6 Gap Analysis: what happens on mega7+flat (clunlock flat1)?
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

R = Path('/srv/dev/projects/ds41-iq1m')
O = Path('/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41')
sys.path[:0] = [str(R / 'iq1s/src/tools'), str(O)]
import dspark_ref as ref

torch.set_num_threads(4)
torch.set_grad_enabled(False)

traces = torch.load(R / 'accept/work/cache/all16_traces.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
def logit(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))

print("=== PART 1: VITERBI / LOOKAHEAD-1 / MARGINALIZED MARKOV DECODING (from cached top-5 + br_d1 + br_d2) ===", flush=True)
# Notice all16_traces.pt ALREADY has exact scores for:
#   r0_id[i, 0..3] with scores r0_val[i, 0..3] (slot 0: base[0] + bias(anc, c))
#   lin_val[i, 1, 0..3], lin_lse[i, 1] (slot 1 given r0_id[0])
#   br_d1_val[i, r-1, 0..1], br_d1_lse[i, r-1] (slot 1 given r0_id[r], for r=1,2,3!)
#   lin_val[i, 2, 0..3], lin_lse[i, 2] (slot 2 given r0_id[0]->a1)
#   br_d2_val[i, r-1, 0..1], br_d2_lse[i, r-1] (slot 2 given r0_id[r]->b1, for r=1,2!)
# THIS LETS US TEST EXACT 1-STEP AND 2-STEP VITERBI & LSE-MARGINALIZED LOOKAHEAD INSTANTLY WITH ZERO WEIGHT I/O!!

for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
    print(f"\n--- {gname} (all anchors, uniform & sequential D5) ---")
    for mode in ('greedy', 'vit1_b0.2', 'vit1_b0.5', 'vit1_b1.0', 'lse1_b0.3', 'lse1_b0.5', 'lse1_b1.0', 'vit2_b0.5', 'vit2_b1.0', 'conf_blend'):
        u_top1 = []; u_em = []; seq_toks = 0; seq_steps = 0; rescued = 0; harmed = 0
        for n in grp:
            t = traces[n]; ids = t['ids']; a = t['a']; A = len(a) - 5
            # Precompute chosen branch r* in {0, 1, 2, 3} for every anchor i
            pick_r = np.zeros(A, dtype=np.int32)
            for i in range(A):
                s0 = t['r0_val'][i, :4].astype(np.float64) # [4]
                # Slot 1 max and lse for each r in 0..3
                s1_max = np.array([t['lin_val'][i, 1, 0], t['br_d1_val'][i, 0, 0], t['br_d1_val'][i, 1, 0], t['br_d1_val'][i, 2, 0]], dtype=np.float64)
                s1_lse = np.array([t['lin_lse'][i, 1],    t['br_d1_lse'][i, 0],    t['br_d1_lse'][i, 1],    t['br_d1_lse'][i, 2]], dtype=np.float64)
                # Slot 2 max for r in 0..2
                s2_max = np.array([t['lin_val'][i, 2, 0], t['br_d2_val'][i, 0, 0], t['br_d2_val'][i, 1, 0], -1e9], dtype=np.float64)
                cf1 = np.array([t['lin_conf'][i, 1], t['br_d1_conf'][i, 0], t['br_d1_conf'][i, 1], t['br_d1_conf'][i, 2]], dtype=np.float64)
                if mode == 'greedy':
                    sc = s0
                elif mode.startswith('vit1_b'):
                    beta = float(mode.split('b')[1])
                    sc = s0 + beta * s1_max
                elif mode.startswith('lse1_b'):
                    beta = float(mode.split('b')[1])
                    sc = s0 + beta * s1_lse
                elif mode.startswith('vit2_b'):
                    beta = float(mode.split('b')[1])
                    sc = s0[:3] + beta * (s1_max[:3] + s2_max[:3])
                elif mode == 'conf_blend':
                    sc = s0 + 0.5 * np.log(np.clip(cf1, 1e-4, 1.0))
                pick_r[i] = int(np.argmax(sc))

            def chain_em(i, r):
                pos = int(a[i])
                if r == 0:
                    em = 1
                    for j in range(5):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                        else: break
                    return em
                else:
                    if int(t['r0_id'][i, r]) != int(ids[pos + 1]): return 1
                    if int(t['br_d1_id'][i, r - 1, 0]) != int(ids[pos + 2]): return 2
                    if r - 1 < 2 and int(t['br_d2_id'][i, r - 1, 0]) == int(ids[pos + 3]):
                        if r == 1 and int(t['br_d3_id'][i]) == int(ids[pos + 4]):
                            return 5
                        return 4
                    return 3

            for i in range(A):
                pos = int(a[i]); r = int(pick_r[i])
                gt = int(ids[pos + 1])
                h_gr = (int(t['r0_id'][i, 0]) == gt)
                h_pk = (int(t['r0_id'][i, r]) == gt)
                if not h_gr and h_pk: rescued += 1
                if h_gr and not h_pk: harmed += 1
                u_top1.append(h_pk)
                u_em.append(chain_em(i, r))
            i = 0
            while i < A:
                em = chain_em(i, int(pick_r[i]))
                seq_toks += em; seq_steps += 1; i += em
        print(f"  {mode:11s} | top1={100*np.mean(u_top1):5.2f}% (resc={rescued:3d}, harm={harmed:3d}) | unif_em={np.mean(u_em):.3f} | seq_em={seq_toks/seq_steps:.3f}", flush=True)

print("\n=== PART 2: ZERO-COST TAIL REUSE (when policy stops at k < 5, all k accept, AND bonus == draft[k]) ===", flush=True)
W_COND = np.array([-0.7399, 0.7782, 0.5061])
CURVES = [
    ("S315_PROSE",   [0, 13.50, 22.00, 26.60, 32.30, 37.00, 41.50], 3.10),
    ("MEGA6_CONC",   [0, 10.52, 18.50, 21.30, 24.00, 26.60, 29.05], 2.90),
    ("MEGA7_FLAT",   [0, 10.20, 16.50, 18.50, 20.50, 22.50, 24.50], 2.50),
    ("GOAL_CONC",    [0,  6.67, 11.20, 12.10, 12.90, 13.70, 14.45], 2.20),
    ("GOAL_LIN",     [0,  6.67,  8.80, 10.30, 11.70, 13.10, 14.45], 2.20),
]

for cname, V, B in CURVES:
    for gname, grp in [('PROSE', PROSE), ('CODE', CODE)]:
        # Compare V2_NOSKIP vs V2_TAIL_REUSE (0-cost reuse of d[k+1..4] when k<4, all k accepted, bonus==d[k])
        # AND check how often tail reuse triggers!
        for reuse in (False, True):
            tt = tm = reused = drafts = 0
            for n in grp:
                t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
                ema_e = 1.0; ema_t = V[1]; i = 0
                tail_ids = []; tail_ps = []
                while i < N:
                    pos = int(a[i]); lam = max(1.0 / V[1], ema_e / ema_t)
                    used_tail = False
                    if reuse and len(tail_ids) > 0:
                        # Zero draft cost! Evaluate best_k over tail_ids[0..len-1]
                        bk = 0; bu = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                        for k in range(1, len(tail_ids) + 1):
                            pr *= tail_ps[k - 1]; ee += pr; u = ee - lam * V[k + 1]
                            if u > bu: bu = u; bk = k
                        if bk >= 1:
                            used_tail = True; reused += 1
                            em = 1
                            for j in range(bk):
                                if tail_ids[j] == int(ids[pos + 1 + j]): em += 1
                                else: break
                            dt = V[bk + 1] # 0.0 ms draft!
                            if em == bk + 1 and bk < len(tail_ids) and int(ids[pos + em]) == tail_ids[bk]:
                                tail_ids = tail_ids[bk + 1:]; tail_ps = tail_ps[bk + 1:]
                            else:
                                tail_ids = []; tail_ps = []
                    if not used_tail:
                        tail_ids = []; tail_ps = []
                        ps = [float(sig(W_COND[0] + W_COND[1]*logit(float(t['lin_conf'][i, j])) +
                                        W_COND[2]*max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1])))) for j in range(5)]
                        bk = 0; bu = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                        for k in range(1, 6):
                            pr *= ps[k - 1]; ee += pr; u = ee - lam * V[k + 1]
                            if u > bu: bu = u; bk = k
                        em = 1
                        for j in range(bk):
                            if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                            else: break
                        dt = B + V[bk + 1]; drafts += 1
                        # Check if bonus token == lin_id[i, bk, 0] and bk < 4!
                        if reuse and em == bk + 1 and bk < 4 and int(ids[pos + em]) == int(t['lin_id'][i, bk, 0]):
                            tail_ids = [int(t['lin_id'][i, j, 0]) for j in range(bk + 1, 5)]
                            tail_ps  = [ps[j] for j in range(bk + 1, 5)]
                    ema_e = 0.90 * ema_e + 0.10 * em; ema_t = 0.90 * ema_t + 0.10 * dt
                    tt += em; tm += dt; i += em
            if not reuse:
                base_tps = 1000.0 * tt / tm
            else:
                new_tps = 1000.0 * tt / tm
                print(f"  {cname:11s} {gname:5s} | base={base_tps:6.2f} -> tail_reuse={new_tps:6.2f} ({new_tps-base_tps:+5.2f}, reused={reused:3d}/{drafts:3d})", flush=True)

print("\n=== PART 3: SUFFIX-IN-TREE & EXACT OPTIMAL SUBTREE DP (M<=6) ===", flush=True)
# Check how often suffix match (L>=2) exists on PROSE/CODE and disagrees with DSpark top-1 AND is right!
for gname, grp in [('PROSE', PROSE), ('CODE', CODE)]:
    tot = has2 = diff2 = sfx_right = dsp_right = 0
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']
        for i in range(len(a) - 5):
            tot += 1
            if int(t['sfx_len'][i]) >= 2 and int(t['sfx_tok'][i, 0]) >= 0:
                has2 += 1
                st = int(t['sfx_tok'][i, 0]); dt0 = int(t['r0_id'][i, 0]); gt = int(ids[int(a[i]) + 1])
                if st != dt0:
                    diff2 += 1
                    if st == gt: sfx_right += 1
                    if dt0 == gt: dsp_right += 1
    print(f"  {gname:5s}: total={tot} sfx(L>=2)={has2} ({100*has2/tot:.1f}%) disagrees_r0={diff2}: sfx_right={sfx_right} ({100*sfx_right/max(1,diff2):.1f}%), dsp_right={dsp_right}")
