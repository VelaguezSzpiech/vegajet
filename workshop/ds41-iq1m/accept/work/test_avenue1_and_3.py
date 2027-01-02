import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
rec = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_recycle.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
def logit(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))
def fit_logreg(X, y, l2=1e-1, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sig(X @ w)
        g = X.T @ (p - y) + l2 * w
        H = (X.T * (p * (1.0 - p))) @ X + l2 * np.eye(X.shape[1])
        w -= np.linalg.solve(H, g)
    return w

# === AVENUE 1: Can anchor token / x_raw norm / previous step predict low E[em] BEFORE running DSpark? ===
print("=== AVENUE 1: PRE-DRAFT PREDICTABILITY OF E[em] ON PROSE ===")
# Check correlation of: (a) x_raw L2 norm, (b) anchor_id, (c) prev_conf, (d) prev_em with next slot0 hit!
feats_pre, ys_pre = [], []
for n in PROSE:
    t = traces[n]; ids = t['ids']; a = t['a']
    xraw = np.load(f'/srv/dev/projects/ds41-iq1m/accept/work/cache/{n}_xraw.npy') # (N, 5120)
    for i in range(1, len(a) - 5):
        pos = int(a[i])
        hit0 = 1.0 if int(t['lin_id'][i, 0, 0]) == int(ids[pos + 1]) else 0.0
        xnorm = float(np.linalg.norm(xraw[i]))
        prev_hit = 1.0 if int(t['lin_id'][i-1, 0, 0]) == int(ids[pos]) else 0.0
        prev_cf0 = float(t['lin_conf'][i-1, 0])
        prev_cf1 = float(t['lin_conf'][i-1, 1])
        feats_pre.append([1.0, xnorm / 100.0, prev_hit, logit(prev_cf0), logit(prev_cf1)])
        ys_pre.append(hit0)
Xp = np.array(feats_pre); yp = np.array(ys_pre)
wp = fit_logreg(Xp, yp)
pp = sig(Xp @ wp)
print(f"Pre-draft PROSE slot0 hit predictor: min={pp.min():.3f} p10={np.percentile(pp,10):.3f} p25={np.percentile(pp,25):.3f} p50={np.percentile(pp,50):.3f} max={pp.max():.3f}")
print(f"  Brier: const={np.var(yp):.4f} vs pre_draft={np.mean((pp-yp)**2):.4f} (R2={1 - np.mean((pp-yp)**2)/np.var(yp):.4f})")
# Check bottom 10% and 20% empirical hit rate
for q in (10, 20, 30):
    thr = np.percentile(pp, q)
    m = pp <= thr
    print(f"  Bottom {q}% (pred<={thr:.3f}, n={m.sum()}): emp slot0 hit = {100*yp[m].mean():.1f}%")

# === AVENUE 3: Conditional-Fresh Exact-RR Recycled Drafting (including lag=1,2,3 and oracle recycle ceiling!) ===
print("\n=== AVENUE 3: RECYCLED DRAFTING ORACLE CEILING vs CONDITIONAL-FRESH RR ===")
# Fit LOPO fresh & recycled top-1 models
d_top1 = {}; d_rec = {l: {} for l in (1, 2, 3)}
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
    for lag in (1, 2, 3):
        rt = rec[n][lag]; m = 5 - lag; XR, yR = [], []
        for idx in range(len(rt['ids'])):
            ic = idx + lag
            if ic >= len(a): break
            pos = int(a[ic])
            if pos + 5 >= len(ids): continue
            for j in range(m):
                if j > 0 and int(rt['ids'][idx, j-1]) != int(ids[pos + j]): break
                XR.append([1.0, logit(float(rt['conf'][idx, j])), max(0.0, float(rt['margin'][idx, j]))])
                yR.append(1.0 if int(rt['ids'][idx, j]) == int(ids[pos + 1 + j]) else 0.0)
        d_rec[lag][n] = (np.array(XR), np.array(yR))

w1_lopo = {h: fit_logreg(np.vstack([d_top1[n][0] for n in names if n != h]), np.concatenate([d_top1[n][1] for n in names if n != h])) for h in names}
wrec_lopo = {l: {h: fit_logreg(np.vstack([d_rec[l][n][0] for n in names if n != h]), np.concatenate([d_rec[l][n][1] for n in names if n != h])) for h in names} for l in (1, 2, 3)}

# Fit a linear predictor of E[fresh_RR_surplus | rec_p0, rec_p1, lag] on LOPO!
# Even simpler: check the ORACLE ceiling when you know true rec_em vs fresh_em at lag=1..3 (choosing rec vs fresh optimally!),
# AND check a sweep over recycle margin threshold tau: recycle iff (rec_surplus > tau) AND (k_rec < 5-lag or p_rec_last < 0.7)!
CURVES = [
    ("MEGA6_LIN",  [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 3.34, 0.25, 0.45),
    ("MEGA6_CONC", [0, 12.35, 23.0, 26.0, 28.8, 31.4, 33.85], 3.34, 0.25, 0.45),
    ("GOAL_LIN",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20, 0.20, 0.35),
    ("GOAL_CONC",  [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20, 0.20, 0.35),
]

for cname, V, Bf, Br, Cd in CURVES:
    # Compare S1_COND vs REC_TAU_BEST vs REC_ORACLE (knows exact rec_em vs fresh_em, still uses practical k selection!)
    out = []
    for tau in (None, -0.1, 0.0, 0.10, 0.20, 0.35, 0.50, 'oracle_choice'):
        tt = tm = recc = steps = 0
        for n in PROSE:
            t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5; w1 = w1_lopo[n]
            i = 0; ema_e = 1.0; ema_t = V[1]; last_fi = -99; last_em = 2
            while i < N:
                pos = int(a[i]); lam = ema_e / ema_t
                # Compute fresh practical choice
                fk = 0; fobj = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                for k in range(1, 6):
                    pr *= float(sig(w1[0] + w1[1]*logit(float(t['lin_conf'][i, k-1])) + w1[2]*max(0.0, float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))))
                    ee += pr; obj = ee - lam * V[k+1]
                    if obj > fobj: fobj = obj; fk = k
                fem = 1
                for j in range(fk):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): fem += 1
                    else: break
                extra_c = Cd if (last_fi >= 0 and i - last_fi > last_em) else 0.0
                fdt = Bf + extra_c + V[fk + 1]

                use_rec = False
                lag = i - last_fi
                if tau is not None and 1 <= lag <= 2 and last_fi >= 0:
                    rt = rec[n][lag]; wrl = wrec_lopo[lag][n]; m_av = 5 - lag
                    rk = 0; robj = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                    for k in range(1, m_av + 1):
                        pr *= float(sig(wrl[0] + wrl[1]*logit(float(rt['conf'][last_fi, k-1])) + wrl[2]*max(0.0, float(rt['margin'][last_fi, k-1]))))
                        ee += pr; obj = ee - lam * V[k+1]
                        if obj > robj: robj = obj; rk = k
                    rem = 1
                    for j in range(rk):
                        if int(rt['ids'][last_fi, j]) == int(ids[pos + 1 + j]): rem += 1
                        else: break
                    rdt = Br + V[rk + 1]
                    if tau == 'oracle_choice':
                        if (rem - lam * rdt) > (fem - lam * fdt): use_rec = True
                    else:
                        if rk >= 1 and (robj - lam * Br) > tau: use_rec = True
                if use_rec:
                    em, dt = rem, rdt; recc += 1
                else:
                    em, dt = fem, fdt; last_fi = i
                ema_e = 0.92 * ema_e + 0.08 * em; ema_t = 0.92 * ema_t + 0.08 * dt
                tt += em; tm += dt; steps += 1; i += em; last_em = em
        lbl = 'S1' if tau is None else ('ORC_REC' if tau == 'oracle_choice' else f't={tau:.2f}')
        out.append(f"{lbl}:{1000*tt/tm:.1f}(r={recc})")
    print(f"PROSE {cname:10s} | " + " ".join(out))
