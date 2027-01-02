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

# Fit LOPO w1 and simplified 5-feature pre_slot[0..2] (using ONLY prev_conf[lag..4] & prev_margin[lag..4]):
# Even simpler: ONE single universal 4-feature predictor for slot s given cached slot jm=min(4, lag+s):
#   [1, logit(prev_conf[jm]), prev_mrg[jm], logit(prev_conf[lag]), float(lag==1)]
d_top1 = {}; d_pre = {s: {} for s in range(3)}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    X1, y1 = [], []
    for i in range(len(a) - 5):
        pos = int(a[i])
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]): break
            X1.append([1.0, logit(float(t['lin_conf'][i, j])), max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))])
            y1.append(1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0)
    d_top1[n] = (np.array(X1), np.array(y1))
    for s in range(3):
        Xp, yp = [], []
        for lag in (1, 2, 3, 4):
            for idx in range(len(a) - 5 - lag):
                ic = idx + lag; pos = int(a[ic])
                ok = True
                for j in range(s):
                    if int(t['lin_id'][ic, j, 0]) != int(ids[pos + 1 + j]): ok = False; break
                if not ok: continue
                jm = min(4, lag + s)
                cf_m = float(t['lin_conf'][idx, jm]); mg_m = max(0.0, float(t['lin_val'][idx, jm, 0] - t['lin_val'][idx, jm, 1]))
                cf_0 = float(t['lin_conf'][idx, lag])
                Xp.append([1.0, logit(cf_m), mg_m, logit(cf_0), float(lag==1)])
                yp.append(1.0 if int(t['lin_id'][ic, s, 0]) == int(ids[pos + 1 + s]) else 0.0)
        d_pre[s][n] = (np.array(Xp), np.array(yp))

w1_lopo = {h: fit_logreg(np.vstack([d_top1[n][0] for n in names if n != h]), np.concatenate([d_top1[n][1] for n in names if n != h])) for h in names}
wp_lopo = {s: {h: fit_logreg(np.vstack([d_pre[s][n][0] for n in names if n != h]), np.concatenate([d_pre[s][n][1] for n in names if n != h])) for h in names} for s in range(3)}

for s in range(3):
    w_all = fit_logreg(np.vstack([d_pre[s][n][0] for n in names]), np.concatenate([d_pre[s][n][1] for n in names]))
    print(f"Pooled 5-param pre_slot[{s}]: {np.round(w_all, 4)}")

def option_val_G(probs, V, lam):
    best_obj = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
    for k in range(1, 6):
        pr *= probs[k - 1]; ee += pr
        obj = ee - lam * V[k + 1]
        if obj > best_obj: best_obj = obj
    return best_obj - (1.0 - lam * V[1])

CURVES = [
    ("MEGA6_LIN",  [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 3.34),
    ("MEGA6_CONC", [0, 12.35, 23.0, 26.0, 28.8, 31.4, 33.85], 3.34),
    ("MEGA6_FLAT", [0, 12.35, 26.0, 28.0, 30.0, 32.0, 33.85], 3.34),
    ("GOAL_LIN",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
    ("GOAL_CONC",  [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
    ("GOAL_SFLAT", [0,  6.67, 12.0, 12.6, 13.2, 13.8, 14.45], 2.20),
    ("DRAFT3",     [0, 26.62, 32.42, 38.84, 46.68, 50.72, 56.75], 3.34),
]

for cname, V, B in CURVES:
    for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
        if gname == 'THINK' and cname not in ('MEGA6_CONC', 'GOAL_CONC'): continue
        parts = []
        for sigma in (None, 0.5, 0.8, 1.0, 1.2):
            tt = tm = skips = 0
            for n in grp:
                t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5; w1 = w1_lopo[n]
                i = 0; ema_e = 1.0; ema_t = V[1]; last_fi = -99
                while i < N:
                    pos = int(a[i]); lam = ema_e / ema_t
                    do_skip = False
                    lag = i - last_fi
                    if sigma is not None and 1 <= lag <= 4 and last_fi >= 0:
                        cf_0 = float(t['lin_conf'][last_fi, lag])
                        zs = []
                        for s in range(3):
                            jm = min(4, lag + s)
                            cf_m = float(t['lin_conf'][last_fi, jm])
                            mg_m = max(0.0, float(t['lin_val'][last_fi, jm, 0] - t['lin_val'][last_fi, jm, 1]))
                            fv = [1.0, logit(cf_m), mg_m, logit(cf_0), float(lag==1)]
                            zs.append(float(np.dot(wp_lopo[s][n], fv)))
                        zs += [zs[2], zs[2]]
                        # 2-point Gauss-Hermite expectation of non-negative option value G!
                        p_hi = [float(sig(z + sigma)) for z in zs]
                        p_lo = [float(sig(z - sigma)) for z in zs]
                        E_G = 0.5 * option_val_G(p_hi, V, lam) + 0.5 * option_val_G(p_lo, V, lam)
                        if E_G < lam * B:
                            do_skip = True
                    if do_skip:
                        em = 1; dt = V[1]; skips += 1
                    else:
                        best_k = 0; best_obj = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                        for k in range(1, 6):
                            cf = float(t['lin_conf'][i, k-1]); mg = max(0.0, float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))
                            pr *= float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*mg))
                            ee += pr; obj = ee - lam * V[k+1]
                            if obj > best_obj: best_obj = obj; best_k = k
                        em = 1
                        for j in range(best_k):
                            if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                            else: break
                        dt = B + V[best_k + 1]; last_fi = i
                    ema_e = 0.92 * ema_e + 0.08 * em; ema_t = 0.92 * ema_t + 0.08 * dt
                    tt += em; tm += dt; i += em
            lbl = 'S1' if sigma is None else f's={sigma:.1f}'
            parts.append(f"{lbl}:{1000*tt/tm:5.1f}({skips:3d})")
        print(f"{cname:10s} {gname:5s} | " + " ".join(parts))
