import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
def logit(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))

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

# Simulate REAL online calibration starting from mega6 priors {12.35, 21.0, 24.5, 27.8, 30.9, 33.85}
# on actual noisy hardware (first step cold spike 1.35x + 10% random cold-miss spikes of +8 ms!)
def sim_online(grp, mode, V_true, B_true, seed=42):
    rng = np.random.default_rng(seed)
    tt = tm = drafts = raws = skips = 0
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
        # Initial cost table (identical to iq_spec_decode.hpp!)
        if mode == 'SHIP':
            V_est = [0.0, 15.2, 23.4, 27.0, 32.2, 35.4, 38.5]
            B_est = 2.70
        else:
            V_est = [0.0, 12.35, 21.0, 24.5, 27.8, 30.9, 33.85]
            B_est = 3.10
        obs = [0] * 7
        ema_e = 1.0; ema_t = V_est[1]; rr_n = 0
        bias_shift = 0.0
        # For monotone linear-concave V[2..6] fit: V[m] = v2_base + slope * (m - 2)
        v2_base = V_est[2]; slope = (V_est[6] - V_est[2]) / 4.0
        last_fi = -99
        i = 0; step_idx = 0
        while i < N:
            pos = int(a[i])
            lam = max(1.0 / V_est[1], (ema_e / ema_t) if rr_n > 0 else (1.0 / V_est[1]))
            # Generate noisy true verify time (first step cold spike + occasional cold expert miss!)
            spike = 1.30 if step_idx == 0 else (1.0 + (0.20 if rng.random() < 0.12 else 0.0))
            if mode == 'PLAIN':
                em = 1; dt = V_true[1] * spike; raws += 1
            elif mode == 'D5':
                em = 1
                for j in range(5):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                dt = B_true + V_true[6] * spike; drafts += 1
            elif mode == 'SHIP':
                bk = 0; br = 1.0 / (B_est + V_est[1]); ee = 1.0; pr = 1.0
                for k in range(1, 6):
                    pr *= float(t['lin_conf'][i, k-1]); ee += pr
                    r = ee / (B_est + V_est[k+1])
                    if r > br: br = r; bk = k
                em = 1
                for j in range(bk):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                v_real = V_true[bk + 1] * spike
                dt = B_true + v_real; drafts += 1
                if bk == 0: raws += 1
                else:
                    V_est[bk + 1] = 0.85 * V_est[bk + 1] + 0.15 * max(0.25 * V_est[1], dt - B_est)
            elif mode in ('V1_BUGGY_A11', 'V1_BUGGY_A12'):
                # Reproduces exact rr_skip_mega6_v3 arm 11 / arm 12 behavior (first_any snap + uncond weights!)
                do_skip = False
                lag = i - last_fi
                if mode == 'V1_BUGGY_A12' and rr_n >= 2 and 1 <= lag <= 4 and last_fi >= 0:
                    cf0 = float(t['lin_conf'][last_fi, lag])
                    zs = [float(np.dot(W_PRE[s], [1.0, logit(float(t['lin_conf'][last_fi, min(4, lag+s)])),
                                                  max(0.0, float(t['lin_val'][last_fi, min(4, lag+s), 0] - t['lin_val'][last_fi, min(4, lag+s), 1])),
                                                  logit(cf0), float(lag==1)])) for s in range(3)]
                    zs += [zs[2], zs[2]]
                    eg = 0.5 * opt_G([float(sig(z+0.5)) for z in zs], V_est, lam) + 0.5 * opt_G([float(sig(z-0.5)) for z in zs], V_est, lam)
                    if eg < lam * B_est: do_skip = True
                if do_skip:
                    em = 1; v_real = V_true[1] * spike; dt = v_real; raws += 1; skips += 1
                    obs[1] += 1; a_ = max(0.15, 1.0 / min(obs[1], 4))
                    V_est[1] = (1 - a_) * V_est[1] + a_ * v_real
                else:
                    ps = [float(sig(W_UNCOND[0] + W_UNCOND[1]*logit(float(t['lin_conf'][i, j])) +
                                    W_UNCOND[2]*max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1])))) for j in range(5)]
                    bk = 0; bu = 1.0 - lam * V_est[1]; ee = 1.0; pr = 1.0
                    for k in range(1, 6):
                        pr *= ps[k-1]; ee += pr; u = ee - lam * V_est[k+1]
                        if u > bu: bu = u; bk = k
                    em = 1
                    for j in range(bk):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                        else: break
                    v_real = V_true[bk + 1] * spike
                    dt = B_true + v_real; drafts += 1; last_fi = i
                    if bk == 0: raws += 1
                    m_idx = bk + 1; first_any = sum(obs[1:]) == 0; old_v = V_est[m_idx]
                    obs[m_idx] += 1; a_ = max(0.15, 1.0 / min(obs[m_idx], 4))
                    V_est[m_idx] = (1 - a_) * old_v + a_ * v_real
                    if first_any:
                        sc = np.clip(V_est[m_idx] / old_v, 0.25, 4.0)
                        for j in range(1, 7):
                            if j != m_idx: V_est[j] *= sc
                    B_est = 0.80 * B_est + 0.20 * B_true
            else:
                # V2_FIXED: (1) Monotone robust (V1, v2_base, slope) table, NO first_any poisoning!
                # (2) Conditional W_COND + online per-prompt bias_shift!
                # (3) For V2_SKIP: bias_shift-aware GH pre-draft skip (never skips on code, skips hard prose!)
                do_skip = False
                lag = i - last_fi
                if mode == 'V2_SKIP' and rr_n >= 2 and 1 <= lag <= 4 and last_fi >= 0:
                    cf0 = float(t['lin_conf'][last_fi, lag])
                    zs = [float(np.dot(W_PRE[s], [1.0, logit(float(t['lin_conf'][last_fi, min(4, lag+s)])),
                                                  max(0.0, float(t['lin_val'][last_fi, min(4, lag+s), 0] - t['lin_val'][last_fi, min(4, lag+s), 1])),
                                                  logit(cf0), float(lag==1)])) + bias_shift for s in range(3)]
                    zs += [zs[2], zs[2]]
                    eg = 0.5 * opt_G([float(sig(z+0.5)) for z in zs], V_est, lam) + 0.5 * opt_G([float(sig(z-0.5)) for z in zs], V_est, lam)
                    if eg < lam * B_est: do_skip = True
                if do_skip:
                    em = 1; v_real = V_true[1] * spike; dt = v_real; raws += 1; skips += 1
                    # Robust clipped update of V_est[1]
                    obs[1] += 1
                    v_clip = np.clip(v_real, 0.6 * V_est[1], 1.4 * V_est[1]) if obs[1] > 1 else np.clip(v_real, 0.5 * V_est[1], 2.0 * V_est[1])
                    a_ = 0.25 if obs[1] <= 4 else 0.15
                    V_est[1] = (1 - a_) * V_est[1] + a_ * v_clip
                else:
                    ps = [float(sig(W_COND[0] + W_COND[1]*logit(float(t['lin_conf'][i, j])) +
                                    W_COND[2]*max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1])) + bias_shift)) for j in range(5)]
                    bk = 0; bu = 1.0 - lam * V_est[1]; ee = 1.0; pr = 1.0
                    for k in range(1, 6):
                        pr *= ps[k-1]; ee += pr; u = ee - lam * V_est[k+1]
                        if u > bu: bu = u; bk = k
                    em = 1
                    for j in range(bk):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                        else: break
                    v_real = V_true[bk + 1] * spike
                    dt = B_true + v_real; drafts += 1; last_fi = i
                    if bk == 0: raws += 1
                    # Robust monotone table update!
                    m_idx = bk + 1
                    obs[m_idx] += 1
                    v_clip = np.clip(v_real, 0.6 * V_est[m_idx], 1.4 * V_est[m_idx]) if obs[m_idx] > 1 else np.clip(v_real, 0.5 * V_est[m_idx], 2.0 * V_est[m_idx])
                    a_ = 0.25 if obs[m_idx] <= 4 else 0.15
                    if m_idx == 1:
                        V_est[1] = (1 - a_) * V_est[1] + a_ * v_clip
                    else:
                        # Update the 2-param linear curve V[m] = v2_base + slope*(m-2) via online gradient!
                        pred = v2_base + slope * (m_idx - 2)
                        err = v_clip - pred
                        v2_base = max(V_est[1] + 0.5, v2_base + a_ * err * (1.0 - 0.15 * (m_idx - 2)))
                        slope = max(0.5, slope + a_ * 0.12 * err * (m_idx - 2))
                        for mm in range(2, 7):
                            V_est[mm] = max(V_est[mm - 1] + 0.5, v2_base + slope * (mm - 2))
                    B_est = 0.80 * B_est + 0.20 * B_true
                    # Online per-prompt logit calibration (bias_shift)!
                    grad = 0.0
                    if bk == 0:
                        y0 = 1.0 if int(t['lin_id'][i, 0, 0]) == int(ids[pos + 1]) else 0.0
                        grad += (y0 - ps[0])
                    else:
                        n_eval = min(bk, em)
                        for j in range(n_eval):
                            grad += ((1.0 if j < em - 1 else 0.0) - ps[j])
                    bias_shift = float(np.clip(bias_shift + 0.15 * grad, -1.5, 1.5))
            if rr_n == 0:
                ema_e = 0.85 * 1.0 + 0.15 * em; ema_t = 0.85 * V_est[1] + 0.15 * dt
            else:
                ema_e = 0.90 * ema_e + 0.10 * em; ema_t = 0.90 * ema_t + 0.10 * dt
            rr_n += 1; tt += em; tm += dt; i += em; step_idx += 1
    return 1000.0 * tt / tm, drafts, raws, skips

CURVES = [
    ("S315_REAL_PROSE", [0, 13.5, 22.0, 26.6, 32.3, 37.0, 41.5], 3.10),
    ("S315_REAL_HARD ", [0, 16.1, 25.0, 32.0, 36.8, 42.2, 48.3], 3.10),
    ("MEGA6_S302_CONC", [0, 10.52, 18.5, 21.3, 24.0, 26.6, 29.05], 2.90),
    ("GOAL_CONC      ", [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
    ("GOAL_LIN       ", [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
]

for cname, V, B in CURVES:
    print(f"\n=== NOISY ONLINE CALIBRATION: {cname} (M1={V[1]:.2f}, M2={V[2]:.2f}, M6={V[6]:.2f}, B={B:.2f}) ===")
    for m in ('PLAIN', 'D5', 'SHIP', 'V1_BUGGY_A11', 'V1_BUGGY_A12', 'V2_NOSKIP', 'V2_SKIP'):
        pt, pd, pr, psk = sim_online(PROSE, m, V, B)
        ct, cd, cr, csk = sim_online(CODE,  m, V, B)
        kt, kd, kr, ksk = sim_online(THINK, m, V, B)
        p2, _, _, _     = sim_online(['prose2'], m, V, B)
        c1, _, c1r, c1s = sim_online(['code1'],  m, V, B)
        print(f"  {m:13s} | PROSE {pt:5.1f} (d={pd:3d},sk={psk:3d}) [p2={p2:5.1f}] | CODE {ct:5.1f} (sk={csk:2d}) [c1={c1:5.1f},r={c1r:2d}] | THINK {kt:5.1f}")
