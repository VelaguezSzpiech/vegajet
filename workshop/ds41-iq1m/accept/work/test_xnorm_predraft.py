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

xnorms = {}
for n in names:
    xr = np.load(f'/srv/dev/projects/ds41-iq1m/accept/work/cache/{n}_xraw.npy')
    xnorms[n] = np.linalg.norm(xr, axis=1)

# 1. Check LOPO predictive power of xnorm ALONE vs prev_conf[lag] vs BOTH!
for label, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
    d_x, d_p, d_b = {}, {}, {}
    for n in names:
        t = traces[n]; ids = t['ids']; a = t['a']; xn = xnorms[n]
        Xx, Xp, Xb, y = [], [], [], []
        for i in range(1, len(a) - 5):
            pos = int(a[i])
            hit0 = 1.0 if int(t['lin_id'][i, 0, 0]) == int(ids[pos + 1]) else 0.0
            cf1 = float(t['lin_conf'][i-1, 1])
            mg1 = max(0.0, float(t['lin_val'][i-1, 1, 0] - t['lin_val'][i-1, 1, 1]))
            Xx.append([1.0, float(xn[i]) / 100.0, math.log(max(1.0, float(xn[i])))])
            Xp.append([1.0, logit(cf1), mg1])
            Xb.append([1.0, float(xn[i]) / 100.0, math.log(max(1.0, float(xn[i]))), logit(cf1), mg1])
            y.append(hit0)
        d_x[n] = (np.array(Xx), np.array(y))
        d_p[n] = (np.array(Xp), np.array(y))
        d_b[n] = (np.array(Xb), np.array(y))
    res = {}
    for k, dd in [('xnorm', d_x), ('prev_cf1', d_p), ('both', d_b)]:
        ps, ys = [], []
        for h in grp:
            w = fit_logreg(np.vstack([dd[n][0] for n in names if n != h]),
                           np.concatenate([dd[n][1] for n in names if n != h]))
            ps.append(sig(dd[h][0] @ w)); ys.append(dd[h][1])
        ps = np.concatenate(ps); ys = np.concatenate(ys)
        b0 = np.var(ys); b = np.mean((ps - ys)**2)
        q20 = np.percentile(ps, 20)
        res[k] = (b, 1 - b/b0, 100*ys[ps <= q20].mean())
    print(f"{label:5s} LOPO slot0 | const={np.var(np.concatenate([d_x[n][1] for n in grp])):.4f} | " +
          " | ".join(f"{k}: B={v[0]:.4f}(R2={v[1]:.3f},bot20={v[2]:.1f}%)" for k,v in res.items()))

# Check mean xnorm on hits vs misses per prompt!
print("\nMean ||x_raw||_2 on PROSE hits vs misses:")
for n in PROSE:
    t = traces[n]; ids = t['ids']; a = t['a']; xn = xnorms[n]
    h = [xn[i] for i in range(len(a)-5) if int(t['lin_id'][i,0,0]) == int(ids[int(a[i])+1])]
    m = [xn[i] for i in range(len(a)-5) if int(t['lin_id'][i,0,0]) != int(ids[int(a[i])+1])]
    print(f"  {n}: hit_mean={np.mean(h):.1f} (std={np.std(h):.1f}) | miss_mean={np.mean(m):.1f} (std={np.std(m):.1f})")

# Also check: what about xnorm AND prev_conf/prev_margin AND target's OWN position/rolling acceptance rate?
# Fit LOPO pre-draft predictor for ALL steps (even lag > 4 or after a skip, using xnorm + rolling_hit_rate!)
# Wait: rolling_hit_rate is just ema_slot0_hit (from previous drafted steps on this prompt)!
d_top1 = {}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    X1, y1 = [], []
    for i in range(len(a)):
        pos = int(a[i])
        if pos + 5 >= len(ids): continue
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]): break
            X1.append([1.0, logit(float(t['lin_conf'][i, j])), max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))])
            y1.append(1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0)
    d_top1[n] = (np.array(X1), np.array(y1))
w1_lopo = {h: fit_logreg(np.vstack([d_top1[n][0] for n in names if n != h]),
                         np.concatenate([d_top1[n][1] for n in names if n != h])) for h in names}

# Fit LOPO pre-draft slot predictors WITH xnorm (available on EVERY step, lag=1..4 OR lag=0/none!)
# Mode A (have_prev: 1<=lag<=4): [1, xnorm/100, logit(cf_m), mg_m, logit(cf_0), mg_0, float(lag==1), float(lag>=3)]
# Mode B (no_prev: lag>4 or first): [1, xnorm/100]
pre_have = {s: {} for s in range(3)}
pre_none = {s: {} for s in range(3)}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']; xn = xnorms[n]
    for s in range(3):
        Xh, yh, Xn, yn = [], [], [], []
        for ic in range(len(a) - 5):
            pos = int(a[ic])
            ok = True
            for j in range(s):
                if int(t['lin_id'][ic, j, 0]) != int(ids[pos + 1 + j]): ok = False; break
            if not ok: continue
            y_s = 1.0 if int(t['lin_id'][ic, s, 0]) == int(ids[pos + 1 + s]) else 0.0
            Xn.append([1.0, float(xn[ic]) / 100.0]); yn.append(y_s)
            for lag in (1, 2, 3, 4):
                idx = ic - lag
                if idx < 0: continue
                j_map = min(4, lag + s)
                cf_m = float(t['lin_conf'][idx, j_map])
                mg_m = max(0.0, float(t['lin_val'][idx, j_map, 0] - t['lin_val'][idx, j_map, 1]))
                cf_0 = float(t['lin_conf'][idx, lag])
                mg_0 = max(0.0, float(t['lin_val'][idx, lag, 0] - t['lin_val'][idx, lag, 1]))
                Xh.append([1.0, float(xn[ic]) / 100.0, logit(cf_m), mg_m, logit(cf_0), mg_0, float(lag==1), float(lag>=3)])
                yh.append(y_s)
        pre_have[s][n] = (np.array(Xh), np.array(yh))
        pre_none[s][n] = (np.array(Xn), np.array(yn))

wh_lopo = {s: {h: fit_logreg(np.vstack([pre_have[s][n][0] for n in names if n != h]),
                             np.concatenate([pre_have[s][n][1] for n in names if n != h])) for h in names} for s in range(3)}
wn_lopo = {s: {h: fit_logreg(np.vstack([pre_none[s][n][0] for n in names if n != h]),
                             np.concatenate([pre_none[s][n][1] for n in names if n != h])) for h in names} for s in range(3)}

# Now simulate C2-SKIP-XNORM across ALL 6 curves!
# Note: Use exact Renewal-Reward option value G = E[max_k (E[em(k)] - lam*V[k+1]) - (1 - lam*V[1])]
# Wait: IMPORTANT! Even when E[p_pre] predicts G < lam*B, there is Jensen's inequality (variance of true p around p_pre)!
# That's why scaling threshold alpha in [0.3..1.0] accounts for the option value of variance!
CURVES = [
    ("MEGA6_LIN",  [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 3.34),
    ("MEGA6_CONC", [0, 12.35, 23.0, 26.0, 28.8, 31.4, 33.85], 3.34),
    ("MEGA6_FLAT", [0, 12.35, 26.0, 28.0, 30.0, 32.0, 33.85], 3.34),
    ("GOAL_LIN",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
    ("GOAL_CONC",  [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
    ("DRAFT3",     [0, 26.62, 32.42, 38.84, 46.68, 50.72, 56.75], 3.34),
]

print("\n=== C2-SKIP WITH XNORM + PREV_CONF/MARGIN (LOPO, ALL 16 CAPTURES) ===")
for cname, V, B in CURVES:
    for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
        parts = []
        for alpha in (None, 0.25, 0.45, 0.65, 0.85):
            tt = tm = skips = 0
            for n in grp:
                t = traces[n]; ids = t['ids']; a = t['a']; xn = xnorms[n]; N = len(a) - 5; w1 = w1_lopo[n]
                i = 0; ema_e = 1.0; ema_t = V[1]; last_fi = -99
                while i < N:
                    pos = int(a[i]); lam = ema_e / ema_t
                    do_skip = False
                    if alpha is not None:
                        lag = i - last_fi
                        p_pre = []
                        if 1 <= lag <= 4 and last_fi >= 0:
                            cf_0 = float(t['lin_conf'][last_fi, lag])
                            mg_0 = max(0.0, float(t['lin_val'][last_fi, lag, 0] - t['lin_val'][last_fi, lag, 1]))
                            for s in range(3):
                                j_map = min(4, lag + s)
                                cf_m = float(t['lin_conf'][last_fi, j_map])
                                mg_m = max(0.0, float(t['lin_val'][last_fi, j_map, 0] - t['lin_val'][last_fi, j_map, 1]))
                                fv = [1.0, float(xn[i])/100.0, logit(cf_m), mg_m, logit(cf_0), mg_0, float(lag==1), float(lag>=3)]
                                p_pre.append(float(sig(np.dot(wh_lopo[s][n], fv))))
                        else:
                            for s in range(3):
                                fv = [1.0, float(xn[i])/100.0]
                                p_pre.append(float(sig(np.dot(wn_lopo[s][n], fv))))
                        p_pre += [p_pre[2], p_pre[2]]
                        best_obj = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                        for k in range(1, 6):
                            pr *= p_pre[k - 1]; ee += pr
                            obj = ee - lam * V[k + 1]
                            if obj > best_obj: best_obj = obj
                        G = best_obj - (1.0 - lam * V[1])
                        if G < alpha * lam * B:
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
            lbl = 'S1' if alpha is None else f'a={alpha:.2f}'
            parts.append(f"{lbl}:{1000*tt/tm:5.1f}(sk={skips:3d})")
        print(f"{cname:10s} {gname:5s} | " + " ".join(parts))
