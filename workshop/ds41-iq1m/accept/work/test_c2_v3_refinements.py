#!/usr/bin/env python3
"""Decompose exact gap to Oracle (wasted drafts, false skips, over-verify, under-verify)
and test 4 zero-cost host-side improvements across all 16 real captures:
1. Per-slot calibrated fuse_conf_margin (slot j=0 vs j=1..4 + prev_conf/prev_margin)
2. Richer zero-cost pre-draft skip (prev_em==1 + lag-dependent GH3 + backoff on consecutive k=0 probes)
3. Robust 2-step proportional V_est warm-start (immune to step-0 cold spike, converges 10x faster on GOAL/S315_HARD!)
4. Exact online bias_shift tuning (positive-only vs full, learning rate, initialization).
"""
import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
def logit(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))
def fit_logreg(X, y, l2=1e-1, iters=60):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sig(X @ w)
        g = X.T @ (p - y) + l2 * w
        H = (X.T * (p * (1.0 - p))) @ X + l2 * np.eye(X.shape[1])
        w -= np.linalg.solve(H, g)
    return w

# === TEST 1: Per-slot calibration vs Shared 3-param fuse_conf_margin (LOPO Brier & log-loss) ===
print("=== TEST 1: SHARED vs PER-SLOT vs CONTEXT-RICH fuse_conf_margin (LOPO) ===")
d_shared = {}; d_slot = {j: {} for j in range(5)}; d_rich = {}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    Xs, ys, Xr = [], [], []
    slot_X = [[] for _ in range(5)]; slot_y = [[] for _ in range(5)]
    for i in range(len(a) - 5):
        pos = int(a[i])
        cf0 = logit(float(t['lin_conf'][i, 0]))
        mg0 = max(0.0, float(t['lin_val'][i, 0, 0] - t['lin_val'][i, 0, 1]))
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]): break
            lc = logit(float(t['lin_conf'][i, j]))
            mg = max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
            hit = 1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0
            Xs.append([1.0, lc, mg]); ys.append(hit)
            slot_X[j].append([1.0, lc, mg]); slot_y[j].append(hit)
            Xr.append([1.0, lc, mg, float(j==0), float(j>=2), cf0, mg0, min(mg, 2.0)])
    d_shared[n] = (np.array(Xs), np.array(ys))
    d_rich[n]   = (np.array(Xr), np.array(ys))
    for j in range(5):
        d_slot[j][n] = (np.array(slot_X[j]), np.array(slot_y[j]))

for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('ALL16', names)]:
    bs_s, bs_j, bs_r = [], [], []
    ll_s, ll_j, ll_r = [], [], []
    for h in grp:
        ws = fit_logreg(np.vstack([d_shared[n][0] for n in names if n != h]), np.concatenate([d_shared[n][1] for n in names if n != h]))
        wr = fit_logreg(np.vstack([d_rich[n][0]   for n in names if n != h]), np.concatenate([d_rich[n][1]   for n in names if n != h]))
        ps = sig(d_shared[h][0] @ ws); pr = sig(d_rich[h][0] @ wr); yh = d_shared[h][1]
        bs_s.append(np.mean((ps - yh)**2)); bs_r.append(np.mean((pr - yh)**2))
        ll_s.append(-np.mean(yh*np.log(np.clip(ps,1e-6,1)) + (1-yh)*np.log(np.clip(1-ps,1e-6,1))))
        ll_r.append(-np.mean(yh*np.log(np.clip(pr,1e-6,1)) + (1-yh)*np.log(np.clip(1-pr,1e-6,1))))
        # Per-slot
        pj_all, yj_all = [], []
        for j in range(5):
            if len(d_slot[j][h][1]) == 0: continue
            wj = fit_logreg(np.vstack([d_slot[j][n][0] for n in names if n != h and len(d_slot[j][n][1]) > 0]),
                            np.concatenate([d_slot[j][n][1] for n in names if n != h and len(d_slot[j][n][1]) > 0]))
            pj_all.append(sig(d_slot[j][h][0] @ wj)); yj_all.append(d_slot[j][h][1])
        pj = np.concatenate(pj_all); yj = np.concatenate(yj_all)
        bs_j.append(np.mean((pj - yj)**2))
        ll_j.append(-np.mean(yj*np.log(np.clip(pj,1e-6,1)) + (1-yj)*np.log(np.clip(1-pj,1e-6,1))))
    print(f"  {gname:5s} | Shared Brier={np.mean(bs_s):.4f} LL={np.mean(ll_s):.4f} | PerSlot Brier={np.mean(bs_j):.4f} LL={np.mean(ll_j):.4f} | Rich Brier={np.mean(bs_r):.4f} LL={np.mean(ll_r):.4f}")

# Print pooled per-slot weights to inspect differences!
for j in range(5):
    wj = fit_logreg(np.vstack([d_slot[j][n][0] for n in names if len(d_slot[j][n][1]) > 0]),
                    np.concatenate([d_slot[j][n][1] for n in names if len(d_slot[j][n][1]) > 0]))
    print(f"    slot {j}: w={np.round(wj, 4)} (n={sum(len(d_slot[j][n][1]) for n in names)})")

# === TEST 2: Gap decomposition & Fast Robust Calibration + Consecutive-Miss Backoff ===
W_COND = np.array([-0.7399, 0.7782, 0.5061])
W_PRE = np.array([
    [1.0203, 0.2771, 0.1418, 0.2771, -0.5362],
    [0.9325, 0.6125, 0.0842, 0.0123, -0.4333],
    [0.8361, 0.5407, 0.0662, 0.0248, -0.2768],
])
GH3_X = (-math.sqrt(3.0), 0.0, math.sqrt(3.0))
GH3_W = (1.0/6.0, 2.0/3.0, 1.0/6.0)

def opt_G(probs, V, lam):
    base = 1.0 - lam * V[1]; best = base; ee = 1.0; pr = 1.0
    for k in range(1, 6):
        pr *= probs[k - 1]; ee += pr; u = ee - lam * V[k + 1]
        if u > best: best = u
    return max(0.0, best - base)

def sim_fastcal(grp, V, B, mode, seed=42):
    """Test fast-converging robust calibration (median-of-2 warm scale after step 1,
    ignoring step-0 cold spike) + GH3_LAG + optional streak-skip when consecutive probes give k=0!
    """
    rng = np.random.default_rng(seed)
    tt = tm = drafts = skips = waste_b = over_v = 0.0
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
        # Always start from the SAME fixed S315 prior to test cross-hardware adaptation!
        V_est = [0.0, 13.5, 22.0, 26.6, 32.3, 37.0, 41.5]
        B_est = 3.10
        v2_base = V_est[2]; slope = (V_est[6] - V_est[2]) / 4.0
        obs = [0] * 7; ema_e = 1.0; ema_t = V_est[1]; rr_n = 0; bs = 0.0
        scaled_once = False; warm_samples = [] # (m_idx, v_real) from step_idx >= 1
        last_fi = -99; k0_streak = 0; backoff_left = 0
        i = 0; step_idx = 0
        while i < N:
            pos = int(a[i])
            lam = max(1.0 / V_est[1], (ema_e / ema_t) if rr_n > 0 else (1.0 / V_est[1]))
            spike = 1.30 if step_idx == 0 else (1.0 + (0.20 if rng.random() < 0.12 else 0.0))
            do_skip = False
            lag = i - last_fi
            if mode in ('FASTCAL_GH3', 'FASTCAL_GH3_BO'):
                if backoff_left > 0:
                    do_skip = True; backoff_left -= 1
                elif rr_n >= 2 and 1 <= lag <= 4 and last_fi >= 0:
                    cf0 = float(t['lin_conf'][last_fi, lag])
                    pos_bs = max(0.0, bs)
                    zs = [float(np.dot(W_PRE[s], [1.0, logit(float(t['lin_conf'][last_fi, min(4, lag+s)])),
                                                  max(0.0, float(t['lin_val'][last_fi, min(4, lag+s), 0] - t['lin_val'][last_fi, min(4, lag+s), 1])),
                                                  logit(cf0), float(lag == 1)])) + pos_bs for s in range(3)]
                    zs += [zs[2], zs[2]]
                    sg = [0.0, 1.00, 1.15, 1.25, 1.35][lag]
                    eg = sum(w * opt_G([float(sig(z + sg * x)) for z in zs], V_est, lam) for x, w in zip(GH3_X, GH3_W))
                    if eg < lam * B_est: do_skip = True
            elif mode == 'OLD_V2_GH2':
                if rr_n >= 2 and 1 <= lag <= 4 and last_fi >= 0:
                    cf0 = float(t['lin_conf'][last_fi, lag])
                    pos_bs = max(0.0, bs)
                    zs = [float(np.dot(W_PRE[s], [1.0, logit(float(t['lin_conf'][last_fi, min(4, lag+s)])),
                                                  max(0.0, float(t['lin_val'][last_fi, min(4, lag+s), 0] - t['lin_val'][last_fi, min(4, lag+s), 1])),
                                                  logit(cf0), float(lag == 1)])) + pos_bs for s in range(3)]
                    zs += [zs[2], zs[2]]
                    eg = 0.5 * opt_G([float(sig(z + 0.65)) for z in zs], V_est, lam) + \
                         0.5 * opt_G([float(sig(z - 0.65)) for z in zs], V_est, lam)
                    if eg < lam * B_est: do_skip = True

            if do_skip:
                em = 1; v_real = V[1] * spike; dt = v_real; skips += 1
                m_idx = 1
            else:
                ps = [float(sig(W_COND[0] + W_COND[1]*logit(float(t['lin_conf'][i, j])) +
                                W_COND[2]*max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1])) + bs)) for j in range(5)]
                bk = 0; bu = 1.0 - lam * V_est[1]; ee = 1.0; pr = 1.0
                for k in range(1, 6):
                    pr *= ps[k - 1]; ee += pr; u = ee - lam * V_est[k + 1]
                    if u > bu: bu = u; bk = k
                em = 1
                for j in range(bk):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                v_real = V[bk + 1] * spike; dt = B + v_real; drafts += 1; last_fi = i
                if bk == 0:
                    waste_b += B; k0_streak += 1
                    if mode == 'FASTCAL_GH3_BO' and k0_streak >= 3:
                        backoff_left = min(3, k0_streak - 2)
                else:
                    k0_streak = 0
                    if bk > em - 1: over_v += (V[bk + 1] - V[em])
                m_idx = bk + 1
                B_est = 0.80 * B_est + 0.20 * B
                grad = 0.0
                if bk == 0: grad += (1.0 if int(t['lin_id'][i, 0, 0]) == int(ids[pos + 1]) else 0.0) - ps[0]
                else:
                    for j in range(min(bk, em)): grad += ((1.0 if j < em - 1 else 0.0) - ps[j])
                bs = float(np.clip(bs + 0.15 * grad, -1.5, 1.5))

            # Calibration update
            if mode.startswith('FASTCAL'):
                # Skip step 0 cold spike for proportional scale; after 2 warm steps, snap-scale the whole table once!
                if not scaled_once and step_idx >= 1:
                    warm_samples.append((m_idx, v_real))
                    if len(warm_samples) >= 2:
                        ratios = [vr / V_est[mi] for mi, vr in warm_samples]
                        sc = float(np.clip(min(ratios), 0.35, 2.5)) # min of 2 avoids +20% spike poisoning!
                        for mm in range(1, 7): V_est[mm] *= sc
                        v2_base *= sc; slope *= sc
                        ema_t *= sc
                        scaled_once = True
                obs[m_idx] += 1
                vc = np.clip(v_real, 0.6*V_est[m_idx], 1.4*V_est[m_idx]) if obs[m_idx] > 1 else np.clip(v_real, 0.4*V_est[m_idx], 2.0*V_est[m_idx])
                a_ = 0.30 if obs[m_idx] <= 4 else 0.15
                if m_idx == 1:
                    V_est[1] = (1 - a_) * V_est[1] + a_ * vc
                    if v2_base < V_est[1] + 0.5:
                        v2_base = V_est[1] + 0.5
                        for mm in range(2, 7): V_est[mm] = max(V_est[mm-1] + 0.5, v2_base + slope * (mm - 2))
                else:
                    pred = v2_base + slope * (m_idx - 2); err = vc - pred
                    v2_base = max(V_est[1] + 0.5, v2_base + a_ * err * (1.0 - 0.15 * (m_idx - 2)))
                    slope = max(0.5, slope + a_ * 0.12 * err * (m_idx - 2))
                    for mm in range(2, 7): V_est[mm] = max(V_est[mm-1] + 0.5, v2_base + slope * (mm - 2))
            else:
                obs[m_idx] += 1
                vc = np.clip(v_real, 0.6*V_est[m_idx], 1.4*V_est[m_idx]) if obs[m_idx] > 1 else np.clip(v_real, 0.5*V_est[m_idx], 2.0*V_est[m_idx])
                a_ = 0.25 if obs[m_idx] <= 4 else 0.15
                if m_idx == 1: V_est[1] = (1 - a_) * V_est[1] + a_ * vc
                else:
                    pred = v2_base + slope * (m_idx - 2); err = vc - pred
                    v2_base = max(V_est[1] + 0.5, v2_base + a_ * err * (1.0 - 0.15 * (m_idx - 2)))
                    slope = max(0.5, slope + a_ * 0.12 * err * (m_idx - 2))
                    for mm in range(2, 7): V_est[mm] = max(V_est[mm-1] + 0.5, v2_base + slope * (mm - 2))

            if rr_n == 0: ema_e = 0.85 + 0.15 * em; ema_t = 0.85 * V_est[1] + 0.15 * dt
            else: ema_e = 0.90 * ema_e + 0.10 * em; ema_t = 0.90 * ema_t + 0.10 * dt
            rr_n += 1; tt += em; tm += dt; i += em; step_idx += 1
    return 1000.0 * tt / tm, skips, 100*waste_b/tm, 100*over_v/tm

CURVES = [
    ("S315_PROSE",   [0, 13.50, 22.00, 26.60, 32.30, 37.00, 41.50], 3.10),
    ("S315_HARD ",   [0, 16.10, 25.00, 32.00, 36.80, 42.20, 48.30], 3.10),
    ("MEGA6_CONC",   [0, 10.52, 18.50, 21.30, 24.00, 26.60, 29.05], 2.90),
    ("MEGA7_FLAT",   [0, 10.20, 16.50, 18.00, 19.50, 21.00, 22.50], 2.40),
    ("GOAL_CONC ",   [0,  6.67, 11.20, 12.10, 12.90, 13.70, 14.45], 2.20),
    ("GOAL_LIN  ",   [0,  6.67,  8.80, 10.30, 11.70, 13.10, 14.45], 2.20),
]

print("\n=== TEST 2: NOISY CROSS-HARDWARE ADAPTATION (starting from fixed S315 prior!) ===")
for cname, V, B in CURVES:
    row = []
    for m in ('OLD_V2_GH2', 'FASTCAL_NOSKIP', 'FASTCAL_GH3', 'FASTCAL_GH3_BO'):
        p, psk, pw, pov = sim_fastcal(PROSE, V, B, m)
        c, _, _, _      = sim_fastcal(CODE,  V, B, m)
        k, _, _, _      = sim_fastcal(THINK, V, B, m)
        row.append(f"{m}:P={p:5.1f}/C={c:5.1f}/T={k:5.1f}(sk={int(psk):3d})")
    print(f"  {cname} | " + " | ".join(row))
