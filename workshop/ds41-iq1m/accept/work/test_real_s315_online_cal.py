import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
def logit(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))

# EXACT REAL MEASURED V[1..6] curves from rr_skip_mega6_v3.log (S315_draft240GiB + mega6):
# Note: in rr_skip_mega6_v3, draft wait+enq = 2.6-3.0 ms, commit = 0.55 ms (~3.2 ms total)
# Subtracting ~2.7 ms from reported median ms by rows gives pure verify times:
REAL_CURVES = [
    ("S315_MEAS_PROSE", [0, 13.5, 22.0, 26.6, 32.3, 37.0, 41.5], 3.10),
    ("S315_MEAS_HARD ", [0, 16.1, 25.0, 32.0, 36.8, 42.2, 48.3], 3.10),
    ("MEGA6_S302_CONC", [0, 10.52, 18.5, 21.3, 24.0, 26.6, 29.05], 2.90),
    ("GOAL_CONC      ", [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
    ("GOAL_LIN       ", [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
]

# Compare:
#  - B0: Plain raw M1
#  - B1: Fixed Depth-5
#  - B2: Shipped Adaptive (stale V[1]=15.2, local ratio, raw conf)
#  - A11_OLD: Cycle 1 arm 11 (unconditional [-0.3218, 0.4766, 0.3135], no online bias_shift)
#  - A12_OLD: Cycle 2 arm 12 (A11 + GH skip s=0.5)
#  - C3_ONLINE: Conditional fused weights [-0.7399, 0.7782, 0.5061] + ONLINE per-prompt logit bias_shift
#               (gradient update on every verified step!) + online-shifted GH pre-draft skip
#               + ALSO test: online prompt-level "raw-mode" / pause when prompt is harder than raw M1!
#               WAIT A SECOND!! Look at prose2 on S315_MEAS_HARD (M1=16.1, M2=25.0, M6=48.3):
#               On hard prose2, drafting costs +3.1 ms EVERY step even when average E[em] is only 1.25!
#               With online bias_shift shifting BOTH p_hat AND pre-draft skip logits z[0..4] by `bias_shift`:
#               - On hard prose2: `bias_shift` quickly drops to `-0.8`, so `E[G]` drops below `lam*B` -> skips ~80% of wasted drafts!!
#               - On easy code1:  `bias_shift` quickly rises to `+0.8`, so `p_hat` rises from 0.81->0.94 -> ZERO unnecessary raw fallbacks AND ZERO skips on code!!

W_UNCOND = np.array([-0.3218, 0.4766, 0.3135])
W_COND   = np.array([-0.7399, 0.7782, 0.5061])
W_PRE = np.array([
    [1.0203, 0.2771, 0.1418, 0.2771, -0.5362],
    [0.9325, 0.6125, 0.0842, 0.0123, -0.4333],
    [0.8361, 0.5407, 0.0662, 0.0248, -0.2768],
])

def opt_G(probs, V, lam):
    base = 1.0 - lam * V[1]; best = base; ee = 1.0; pr = 1.0
    for k in range(1, 6):
        pr *= probs[k-1]; ee += pr
        u = ee - lam * V[k+1]
        if u > best: best = u
    return max(0.0, best - base)

def sim(grp, mode, V, B):
    tt = tm = drafts = steps = 0
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
        i = 0; ema_e = 1.0; ema_t = V[1]; last_fi = -99
        bias_shift = 0.0
        # Also track running hit/miss for online bias_shift (including when k=0 checks if draft[0] matched raw_step!)
        while i < N:
            pos = int(a[i]); lam = max(1.0 / V[1], ema_e / ema_t)
            if mode == 'B0_PLAIN':
                em = 1; dt = V[1]
            elif mode == 'B1_D5':
                em = 1
                for j in range(5):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                dt = B + V[6]; drafts += 1
            elif mode == 'B2_SHIP':
                Vs = [0, 15.2, V[2], V[3], V[4], V[5], V[6]]
                bk = 0; br = 1.0 / (2.7 + Vs[1]); ee = 1.0; pr = 1.0
                for k in range(1, 6):
                    pr *= float(t['lin_conf'][i, k-1]); ee += pr
                    r = ee / (2.7 + Vs[k+1])
                    if r > br: br = r; bk = k
                em = 1
                for j in range(bk):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                dt = B + V[bk + 1]; drafts += 1
            else:
                use_skip = mode in ('A12_OLD', 'C3_ONLINE_SKIP', 'C3_SHIFT_ONLY_SKIP', 'C3_ADAPT_SKIP')
                use_cond = mode.startswith('C3')
                use_shift = mode in ('C3_ONLINE_NOSKIP', 'C3_ONLINE_SKIP', 'C3_ADAPT_SKIP')
                lag = i - last_fi
                do_skip = False
                max_lag = 8 if mode == 'C3_ADAPT_SKIP' else 4
                if use_skip and 1 <= lag <= max_lag and last_fi >= 0:
                    # For lag 1..4 use cached prev_conf/margin + bias_shift; for lag 5..8 use last_fi slot 4 + bias_shift
                    clag = min(lag, 4)
                    cf0 = float(t['lin_conf'][last_fi, clag])
                    zs = []
                    for s in range(3):
                        jm = min(4, clag + s)
                        cfm = float(t['lin_conf'][last_fi, jm])
                        mgm = max(0.0, float(t['lin_val'][last_fi, jm, 0] - t['lin_val'][last_fi, jm, 1]))
                        fv = np.array([1.0, logit(cfm), mgm, logit(cf0), float(clag==1)])
                        z = float(np.dot(W_PRE[s], fv)) + (bias_shift if use_shift else 0.0)
                        zs.append(z)
                    zs += [zs[2], zs[2]]
                    sigma = 0.5
                    p_hi = [float(sig(z + sigma)) for z in zs]
                    p_lo = [float(sig(z - sigma)) for z in zs]
                    eg = 0.5 * opt_G(p_hi, V, lam) + 0.5 * opt_G(p_lo, V, lam)
                    if eg < lam * B:
                        do_skip = True
                if do_skip:
                    em = 1; dt = V[1]
                else:
                    ww = W_COND if use_cond else W_UNCOND
                    ps = []
                    for j in range(5):
                        cf = float(t['lin_conf'][i, j]); mg = max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
                        z = ww[0] + ww[1]*logit(cf) + ww[2]*mg + (bias_shift if use_shift else 0.0)
                        ps.append(float(sig(z)))
                    bk = 0; bu = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                    for k in range(1, 6):
                        pr *= ps[k-1]; ee += pr; u = ee - lam * V[k+1]
                        if u > bu: bu = u; bk = k
                    em = 1
                    for j in range(bk):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                        else: break
                    dt = B + V[bk + 1]; drafts += 1; last_fi = i
                    # Online per-prompt logistic-regression gradient update on bias_shift!
                    # Notice: EVEN WHEN bk==0 (raw_step), we know whether draft_ids[0] == next_tok (exact slot-0 label!!)!
                    if use_shift:
                        # Slot 0 is ALWAYS observed (even on raw_step when drafted > 0!)
                        obs_slots = max(1, min(bk, em)) # slots 0..min(bk-1, em-1) were evaluated conditionally!
                        # Actually: if bk==0, slot 0 hit is (lin_id[i,0,0] == ids[pos+1]).
                        # If bk>=1, slots 0..min(bk-1, em-1) are all evaluated (slots 0..em-2 hit, slot em-1 missed if em-1 < bk)!
                        grad = 0.0
                        if bk == 0:
                            y0 = 1.0 if int(t['lin_id'][i, 0, 0]) == int(ids[pos + 1]) else 0.0
                            grad += (y0 - ps[0])
                        else:
                            n_eval = min(bk, em) # if em==bk+1, all bk slots hit; else slots 0..em-2 hit and slot em-1 missed!
                            for j in range(n_eval):
                                yj = 1.0 if j < em - 1 else 0.0
                                grad += (yj - ps[j])
                        bias_shift = float(np.clip(bias_shift + 0.18 * grad, -1.8, 1.8))
            ema_e = 0.92 * ema_e + 0.08 * em; ema_t = 0.92 * ema_t + 0.08 * dt
            tt += em; tm += dt; steps += 1; i += em
    return 1000.0 * tt / tm, tt / steps, drafts

MODES = ['B0_PLAIN', 'B1_D5', 'B2_SHIP', 'A11_OLD', 'A12_OLD', 'C3_ONLINE_NOSKIP', 'C3_ONLINE_SKIP', 'C3_ADAPT_SKIP']
for cname, V, B in REAL_CURVES:
    print(f"\n=== {cname} (M1={V[1]:.2f}, M2={V[2]:.2f}, M6={V[6]:.2f}, B={B:.2f}) ===")
    for m in MODES:
        pt, pts, pd = sim(PROSE, m, V, B)
        ct, cts, cd = sim(CODE,  m, V, B)
        kt, kts, kd = sim(THINK, m, V, B)
        # Also print prose2 specifically since prose2 was the hard prompt in rr_skip_mega6_v3!
        p2t, _, p2d = sim(['prose2'], m, V, B)
        c1t, _, c1d = sim(['code1'],  m, V, B)
        print(f"  {m:16s} | PROSE {pt:5.1f} (d={pd:3d}) [p2={p2t:5.1f}] | CODE {ct:5.1f} (d={cd:3d}) [c1={c1t:5.1f}] | THINK {kt:5.1f}")
