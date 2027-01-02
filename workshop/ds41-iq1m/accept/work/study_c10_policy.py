#!/usr/bin/env python3
"""Evaluate Structure 2 (pre-draft skip consistency: full bias_shift_ + negative-EV backoff
+ mega15 cost prior) across all 16 real captures AND hard/foreign-prose acceptance regimes."""
import math, numpy as np, torch

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))
def logit(p):
    p = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p / (1.0 - p))

W_COND = (-0.7399, 0.7782, 0.5061)
W_PRE = (
    (1.0203, 0.2771, 0.1418, 0.2771, -0.5362),
    (0.9325, 0.6125, 0.0842, 0.0123, -0.4333),
    (0.8361, 0.5407, 0.0662, 0.0248, -0.2768),
)
LAG_SIGMA = (0.0, 1.00, 1.15, 1.25, 1.35)
GH3_X = (-math.sqrt(3.0), 0.0, math.sqrt(3.0))
GH3_W = (1.0/6.0, 2.0/3.0, 1.0/6.0)

def opt_G(probs, V, lam):
    base = 1.0 - lam * V[1]
    best = base; ee = 1.0; pr = 1.0
    for k in range(1, 6):
        pr *= probs[k - 1]; ee += pr
        u = ee - lam * V[k + 1]
        if u > best: best = u
    return max(0.0, best - base)

def best_k(probs, V, lam):
    bk = 0; bu = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
    for k in range(1, 6):
        pr *= probs[k - 1]; ee += pr
        u = ee - lam * V[k + 1]
        if u > bu: bu = u; bk = k
    return bk

def run_sim(grp, V_true, B_true, mode, hard_drop=0.0, N_max=150):
    """Exact mirror of C++ ConfidencePolicy (ram_draft_loop.hpp).
    hard_drop > 0 randomly corrupts draft tokens with prob hard_drop (simulating
    foreign/hard prose where DSpark is overconfident, matching held20_1!)."""
    rng = np.random.default_rng(12345)
    tot_tok = 0; tot_ms = 0.0; tot_steps = 0; tot_drafts = 0; tot_waste = 0; tot_skips = 0
    for name in grp:
        t = traces[name]; ids = t['ids']; a = t['a']
        N = min(N_max, len(a) - 5)
        if mode == 'V3_CURR':
            V_est = [0.0, 13.5, 22.0, 26.6, 32.3, 37.0, 41.5]
            B_est = 3.10
        else:
            V_est = [0.0, 11.7, 19.2, 22.5, 26.5, 30.0, 31.0]
            B_est = 2.60
        v2_base = V_est[2]; v_slope = max(0.5, (V_est[6] - V_est[2]) * 0.25)
        obs = [0] * 7; draft_obs = 0
        ema_e = 0.0; ema_w = 0.0; rr_n = 0; bs = 0.0
        warm_scaled = False; warm_r = []
        have_last = False; last_pos = -99; last_rc = [0.5]*5; last_mg = [0.0]*5
        skip_rem = 0; k0_streak = 0
        i = 0; step_idx = 0
        while i < N:
            pos = int(a[i])
            raw_rate = 1.0 / V_est[1]
            lam = max(raw_rate, ema_e / ema_w) if (rr_n > 0 and ema_w > 0.0) else raw_rate
            do_skip = False
            if skip_rem > 0:
                skip_rem -= 1
                do_skip = True
            elif have_last and rr_n >= 2 and pos > last_pos:
                lag = pos - last_pos
                if 1 <= lag <= 4:
                    lc0 = logit(last_rc[lag])
                    is1 = 1.0 if lag == 1 else 0.0
                    if mode == 'V3_CURR':
                        eff_bs = max(0.0, bs)
                    else:
                        eff_bs = bs
                    z = [0.0]*5
                    for s in range(3):
                        jm = min(4, lag + s)
                        z[s] = (W_PRE[s][0] + W_PRE[s][1]*logit(last_rc[jm]) +
                                W_PRE[s][2]*last_mg[jm] + W_PRE[s][3]*lc0 +
                                W_PRE[s][4]*is1 + eff_bs)
                    z[3] = z[2]; z[4] = z[2]
                    sg = LAG_SIGMA[lag]
                    eg = 0.0
                    for qx, qw in zip(GH3_X, GH3_W):
                        pq = [sig(z[s] + sg * qx) for s in range(5)]
                        eg += qw * opt_G(pq, V_est, lam)
                    if eg < lam * B_est:
                        do_skip = True
                elif mode == 'S2_FULL_BS_BO' and lag > 4 and bs < -0.35:
                    # When text is systematically hard (negative bias_shift), check stationary
                    # prior expected option value shifted by bs before forcing a probe!
                    # Allow periodic probe every 8 steps so recovery is fast if text gets easier.
                    if (lag % 8) != 0:
                        do_skip = True

            if do_skip:
                tot_skips += 1
                w = V_true[1]
                em = 1
                tot_tok += em; tot_ms += w; tot_steps += 1
                # update V_est[1]
                if not warm_scaled and step_idx >= 1:
                    warm_r.append(w / V_est[1])
                    if len(warm_r) >= 2:
                        sc = max(0.35, min(2.5, min(warm_r[0], warm_r[1])))
                        if sc < 0.75 or sc > 1.35:
                            for mm in range(1, 7): V_est[mm] *= sc
                            v2_base *= sc; v_slope = max(0.5, v_slope * sc)
                            if ema_w > 0: ema_w *= sc
                        warm_scaled = True
                obs[1] += 1
                a_v = 0.30 if obs[1] <= 4 else 0.15
                V_est[1] = (1.0 - a_v) * V_est[1] + a_v * w
                if v2_base < V_est[1] + 0.5:
                    v2_base = V_est[1] + 0.5
                    for mm in range(2, 7): V_est[mm] = max(V_est[mm-1] + 0.5, v2_base + v_slope * (mm - 2))
                if rr_n == 0: ema_e = 1.0; ema_w = 0.85*V_est[1] + 0.15*w
                else: ema_e = 0.9*ema_e + 0.1*1.0; ema_w = 0.9*ema_w + 0.1*w
                rr_n += 1; step_idx += 1; i += 1
                continue

            # Run draft
            tot_drafts += 1
            rc = [float(t['lin_conf'][i, j]) for j in range(5)]
            mg = [max(0.0, min(40.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))) for j in range(5)]
            probs = [sig(W_COND[0] + W_COND[1]*logit(rc[j]) + W_COND[2]*mg[j]) for j in range(5)]
            last_rc = rc; last_mg = mg; last_pos = pos; have_last = True
            sp = [sig(logit(probs[j]) + bs) for j in range(5)]
            k = best_k(sp, V_est, lam)

            # Real match check (with optional hard_drop for foreign-prose simulation)
            real_hits = []
            for j in range(5):
                h = (int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]))
                if h and hard_drop > 0.0 and rng.random() < hard_drop:
                    h = False
                real_hits.append(h)

            if k == 0:
                tot_waste += 1
                k0_streak += 1
                if mode == 'S2_FULL_BS_BO' and k0_streak >= 2:
                    skip_rem = min(6, 1 << (k0_streak - 2))  # 1, 2, 4, 6
                w = B_true + V_true[1]
                em = 1
                first_m = real_hits[0]
            else:
                k0_streak = 0
                w = B_true + V_true[k + 1]
                acc = 0
                for j in range(k):
                    if real_hits[j]: acc += 1
                    else: break
                em = 1 + acc
                first_m = (acc >= 1)

            tot_tok += em; tot_ms += w; tot_steps += 1
            # Update B_est
            draft_obs += 1
            da = 0.25 if draft_obs <= 4 else 0.20
            B_est = (1.0 - da) * B_est + da * B_true
            # Update V_est
            m_idx = k + 1
            v_obs = w - B_true
            if not warm_scaled and step_idx >= 1:
                warm_r.append(v_obs / V_est[m_idx])
                if len(warm_r) >= 2:
                    sc = max(0.35, min(2.5, min(warm_r[0], warm_r[1])))
                    if sc < 0.75 or sc > 1.35:
                        for mm in range(1, 7): V_est[mm] *= sc
                        v2_base *= sc; v_slope = max(0.5, v_slope * sc)
                        if ema_w > 0: ema_w *= sc
                    warm_scaled = True
            obs[m_idx] += 1
            a_v = 0.30 if obs[m_idx] <= 4 else 0.15
            if m_idx == 1:
                V_est[1] = (1.0 - a_v) * V_est[1] + a_v * v_obs
            else:
                dm = float(m_idx - 2)
                err = v_obs - (v2_base + v_slope * dm)
                v2_base = max(V_est[1] + 0.5, v2_base + a_v * err * (1.0 - 0.15 * dm))
                v_slope = max(0.5, v_slope + a_v * 0.12 * err * dm)
                for mm in range(2, 7): V_est[mm] = max(V_est[mm-1] + 0.5, v2_base + v_slope * (mm - 2))
            # Update bias_shift
            grad = 0.0
            if k == 0:
                grad += (1.0 if first_m else 0.0) - sp[0]
            else:
                for j in range(min(k, em)):
                    grad += (1.0 if (j + 1 < em) else 0.0) - sp[j]
            bs = max(-1.5, min(1.5, bs + 0.15 * grad))
            # Update RR ema
            if rr_n == 0: ema_e = 0.85 + 0.15*em; ema_w = 0.85*V_est[1] + 0.15*w
            else: ema_e = 0.9*ema_e + 0.1*em; ema_w = 0.9*ema_w + 0.1*w
            rr_n += 1; step_idx += 1; i += em

    tps = 1000.0 * tot_tok / tot_ms
    return tps, tot_tok/tot_steps, tot_drafts, tot_waste, tot_skips, tot_ms/tot_steps

V_M15 = [0.0, 12.1, 19.6, 22.8, 26.8, 30.2, 31.4]
V_GOAL = [0.0, 6.67, 10.5, 12.0, 13.5, 14.5, 15.0]
for label, grp, V, B, hd, N_max in [
    ("PROSE_M15 (N=150)", PROSE, V_M15, 2.7, 0.0, 150),
    ("PROSE_M15_SHORT (N=63)", PROSE, V_M15, 3.0, 0.0, 63),
    ("HARD_PROSE_d35 (N=63)", PROSE, V_M15, 3.4, 0.35, 63),
    ("HARD_PROSE_d55 (N=63)", PROSE, V_M15, 3.6, 0.55, 63),
    ("CODE_M15 (N=150)", CODE, V_M15, 2.6, 0.0, 150),
    ("THINK_M15 (N=150)", THINK, V_M15, 2.6, 0.0, 150),
    ("PROSE_GOAL (N=150)", PROSE, V_GOAL, 1.5, 0.0, 150),
]:
    print(f"=== {label} (plain={1000/V[1]:.1f} tok/s) ===")
    base_tps = None
    for m in ('V3_CURR', 'S2_FULL_BS', 'S2_FULL_BS_BO'):
        tps, tps_s, dr, wst, sk, ms_st = run_sim(grp, V, B, m, hard_drop=hd, N_max=N_max)
        if base_tps is None: base_tps = tps
        us_saved_per_tok = (1000.0/base_tps - 1000.0/tps) * 1000.0
        print(f"  {m:14s}: {tps:6.2f} tok/s ({(tps/base_tps-1)*100:+5.2f}%, {us_saved_per_tok:+6.0f} us/tok) | tok/st={tps_s:.2f} | drafts={dr:3d} waste={wst:3d} ({100*wst/max(1,dr):4.1f}%) skips={sk:3d}")
