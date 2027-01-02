#!/usr/bin/env python3
"""Measure exact empirical residual std sigma_z[lag] = std(z_fresh - z_pre) on all 16 captures
and compare 2-pt GH (sigma=0.65) vs 3-pt GH with exact lag-dependent sigma_z[lag] across ALL
linear, flat, and concave curves (noiseless AND noisy online calibration)!
"""
import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
def logit(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))

W_COND = np.array([-0.7399, 0.7782, 0.5061])
W_PRE = np.array([
    [1.0203, 0.2771, 0.1418, 0.2771, -0.5362],
    [0.9325, 0.6125, 0.0842, 0.0123, -0.4333],
    [0.8361, 0.5407, 0.0662, 0.0248, -0.2768],
])

# 1. Measure empirical residual z_fresh[s] - z_pre[s] by lag=1..4 and slot s=0..2!
print("=== EMPIRICAL RESIDUAL z_fresh - z_pre BY LAG & SLOT (ALL 16 PROMPTS) ===")
for lag in (1, 2, 3, 4):
    res = [[] for _ in range(3)]
    for n in names:
        t = traces[n]; a = t['a']; N = len(a) - 5
        for idx in range(N - lag):
            ic = idx + lag
            lc0 = logit(float(t['lin_conf'][idx, lag]))
            for s in range(3):
                jm = min(4, lag + s)
                z_pre = float(np.dot(W_PRE[s], [1.0, logit(float(t['lin_conf'][idx, jm])),
                                                max(0.0, float(t['lin_val'][idx, jm, 0] - t['lin_val'][idx, jm, 1])),
                                                lc0, float(lag == 1)]))
                z_fr  = float(W_COND[0] + W_COND[1]*logit(float(t['lin_conf'][ic, s])) +
                              W_COND[2]*max(0.0, float(t['lin_val'][ic, s, 0] - t['lin_val'][ic, s, 1])))
                res[s].append(z_fr - z_pre)
    means = [np.mean(r) for r in res]
    stds  = [np.std(r) for r in res]
    # Also correlation between slot 0 and slot 1 residuals!
    c01 = np.corrcoef(res[0], res[1])[0, 1]
    c02 = np.corrcoef(res[0], res[2])[0, 1]
    print(f"  lag={lag}: mean=({means[0]:+.2f},{means[1]:+.2f},{means[2]:+.2f}) std=({stds[0]:.2f},{stds[1]:.2f},{stds[2]:.2f}) corr(0,1)={c01:.2f} corr(0,2)={c02:.2f}")

def opt_G(probs, V, lam):
    base = 1.0 - lam * V[1]; best = base; ee = 1.0; pr = 1.0
    for k in range(1, 6):
        pr *= probs[k - 1]; ee += pr; u = ee - lam * V[k + 1]
        if u > best: best = u
    return max(0.0, best - base)

# 3-point Gauss-Hermite for N(0, 1): nodes {-sqrt(3), 0, +sqrt(3)}, weights {1/6, 2/3, 1/6}
# 5-point Gauss-Hermite for N(0, 1):
GH3_X = (-math.sqrt(3.0), 0.0, math.sqrt(3.0))
GH3_W = (1.0/6.0, 2.0/3.0, 1.0/6.0)

def sim(grp, V, B, mode, noisy=True, seed=42):
    rng = np.random.default_rng(seed)
    tt = tm = drafts = skips = 0
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
        V_est = [0.0, 13.5, 22.0, 26.6, 32.3, 37.0, 41.5] if noisy else list(V)
        B_est = 3.10 if noisy else B
        v2_base = V_est[2]; slope = (V_est[6] - V_est[2]) / 4.0
        obs = [0] * 7; ema_e = 1.0; ema_t = V_est[1]; rr_n = 0; bs = 0.0
        last_fi = -99; i = 0; step_idx = 0
        while i < N:
            pos = int(a[i])
            lam = max(1.0 / V_est[1], (ema_e / ema_t) if rr_n > 0 else (1.0 / V_est[1]))
            spike = (1.30 if step_idx == 0 else (1.0 + (0.20 if rng.random() < 0.12 else 0.0))) if noisy else 1.0
            do_skip = False
            lag = i - last_fi
            if mode != 'NOSKIP' and rr_n >= 2 and 1 <= lag <= 4 and last_fi >= 0:
                cf0 = float(t['lin_conf'][last_fi, lag])
                pos_bs = max(0.0, bs) if noisy else 0.0
                zs = [float(np.dot(W_PRE[s], [1.0, logit(float(t['lin_conf'][last_fi, min(4, lag+s)])),
                                              max(0.0, float(t['lin_val'][last_fi, min(4, lag+s), 0] - t['lin_val'][last_fi, min(4, lag+s), 1])),
                                              logit(cf0), float(lag == 1)])) + pos_bs for s in range(3)]
                zs += [zs[2], zs[2]]
                if mode == 'GH2_065':
                    eg = 0.5 * opt_G([float(sig(z + 0.65)) for z in zs], V_est, lam) + \
                         0.5 * opt_G([float(sig(z - 0.65)) for z in zs], V_est, lam)
                elif mode == 'GH3_100':
                    eg = sum(w * opt_G([float(sig(z + 1.00 * x)) for z in zs], V_est, lam) for x, w in zip(GH3_X, GH3_W))
                elif mode == 'GH3_120':
                    eg = sum(w * opt_G([float(sig(z + 1.20 * x)) for z in zs], V_est, lam) for x, w in zip(GH3_X, GH3_W))
                elif mode == 'GH3_140':
                    eg = sum(w * opt_G([float(sig(z + 1.40 * x)) for z in zs], V_est, lam) for x, w in zip(GH3_X, GH3_W))
                elif mode == 'GH3_LAG':
                    # Exact lag-dependent sigma (increases with lag 1..4)
                    sg = [0.0, 1.00, 1.15, 1.25, 1.35][lag]
                    eg = sum(w * opt_G([float(sig(z + sg * x)) for z in zs], V_est, lam) for x, w in zip(GH3_X, GH3_W))
                if eg < lam * B_est:
                    do_skip = True
            if do_skip:
                em = 1; v_real = V[1] * spike; dt = v_real; skips += 1
                if noisy:
                    obs[1] += 1
                    vc = np.clip(v_real, 0.6*V_est[1], 1.4*V_est[1]) if obs[1] > 1 else np.clip(v_real, 0.5*V_est[1], 2.0*V_est[1])
                    a_ = 0.25 if obs[1] <= 4 else 0.15
                    V_est[1] = (1 - a_) * V_est[1] + a_ * vc
            else:
                ps = [float(sig(W_COND[0] + W_COND[1]*logit(float(t['lin_conf'][i, j])) +
                                W_COND[2]*max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1])) + (bs if noisy else 0.0))) for j in range(5)]
                bk = 0; bu = 1.0 - lam * V_est[1]; ee = 1.0; pr = 1.0
                for k in range(1, 6):
                    pr *= ps[k - 1]; ee += pr; u = ee - lam * V_est[k + 1]
                    if u > bu: bu = u; bk = k
                em = 1
                for j in range(bk):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                v_real = V[bk + 1] * spike; dt = B + v_real; drafts += 1; last_fi = i
                if noisy:
                    m_idx = bk + 1; obs[m_idx] += 1
                    vc = np.clip(v_real, 0.6*V_est[m_idx], 1.4*V_est[m_idx]) if obs[m_idx] > 1 else np.clip(v_real, 0.5*V_est[m_idx], 2.0*V_est[m_idx])
                    a_ = 0.25 if obs[m_idx] <= 4 else 0.15
                    if m_idx == 1:
                        V_est[1] = (1 - a_) * V_est[1] + a_ * vc
                    else:
                        pred = v2_base + slope * (m_idx - 2); err = vc - pred
                        v2_base = max(V_est[1] + 0.5, v2_base + a_ * err * (1.0 - 0.15 * (m_idx - 2)))
                        slope = max(0.5, slope + a_ * 0.12 * err * (m_idx - 2))
                        for mm in range(2, 7):
                            V_est[mm] = max(V_est[mm - 1] + 0.5, v2_base + slope * (mm - 2))
                    B_est = 0.80 * B_est + 0.20 * B
                    grad = 0.0
                    if bk == 0: grad += (1.0 if int(t['lin_id'][i, 0, 0]) == int(ids[pos + 1]) else 0.0) - ps[0]
                    else:
                        for j in range(min(bk, em)): grad += ((1.0 if j < em - 1 else 0.0) - ps[j])
                    bs = float(np.clip(bs + 0.15 * grad, -1.5, 1.5))
            if rr_n == 0: ema_e = 0.85 + 0.15 * em; ema_t = 0.85 * V_est[1] + 0.15 * dt
            else: ema_e = 0.90 * ema_e + 0.10 * em; ema_t = 0.90 * ema_t + 0.10 * dt
            rr_n += 1; tt += em; tm += dt; i += em; step_idx += 1
    return 1000.0 * tt / tm, skips

CURVES = [
    ("S315_PROSE",   [0, 13.50, 22.00, 26.60, 32.30, 37.00, 41.50], 3.10),
    ("S315_HARD ",   [0, 16.10, 25.00, 32.00, 36.80, 42.20, 48.30], 3.10),
    ("MEGA6_CONC",   [0, 10.52, 18.50, 21.30, 24.00, 26.60, 29.05], 2.90),
    ("MEGA7_FLAT",   [0, 10.20, 16.50, 18.00, 19.50, 21.00, 22.50], 2.40),
    ("GOAL_CONC ",   [0,  6.67, 11.20, 12.10, 12.90, 13.70, 14.45], 2.20),
    ("GOAL_LIN  ",   [0,  6.67,  8.80, 10.30, 11.70, 13.10, 14.45], 2.20),
]

for noisy in (False, True):
    print(f"\n=== {'NOISY ONLINE' if noisy else 'EXACT CURVE'}: 2-pt vs 3-pt GH PRE-DRAFT SKIP (PROSE / CODE / THINK) ===")
    for cname, V, B in CURVES:
        parts = []
        for m in ('NOSKIP', 'GH2_065', 'GH3_100', 'GH3_120', 'GH3_140', 'GH3_LAG'):
            p, ps = sim(PROSE, V, B, m, noisy=noisy)
            c, _  = sim(CODE,  V, B, m, noisy=noisy)
            k, _  = sim(THINK, V, B, m, noisy=noisy)
            parts.append(f"{m}:{p:5.1f}/{c:5.1f}/{k:5.1f}(sk={ps:3d})")
        print(f"  {cname} | " + " | ".join(parts))
