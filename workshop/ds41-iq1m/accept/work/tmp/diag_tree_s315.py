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

# Properly calibrate runner-up prob P(rank r | slot) using softmax prob sm_r + conf + gap!
# Features: [1, logit(sm_r), logit(conf), s0 - sr, float(r==1)]
d_top1, d_run = {}, {}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    X1, y1, Xr, yr = [], [], [], []
    for i in range(len(a)):
        pos = int(a[i])
        if pos + 5 >= len(ids): continue
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]): break
            cf = float(t['lin_conf'][i, j])
            v0 = float(t['lin_val'][i, j, 0]); v1 = float(t['lin_val'][i, j, 1])
            X1.append([1.0, logit(cf), max(0.0, v0 - v1)])
            y1.append(1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0)
            if j == 0:
                lse = float(t['r0_lse'][i]); sm = np.exp(np.clip(t['r0_val'][i] - lse, -20, 0))
                for r in range(1, 5):
                    Xr.append([1.0, logit(float(sm[r])), logit(cf), max(0.0, float(t['r0_val'][i, 0] - t['r0_val'][i, r])), float(r==1)])
                    yr.append(1.0 if int(t['r0_id'][i, r]) == int(ids[pos + 1]) else 0.0)
            elif j == 1:
                lse = float(t['lin_lse'][i, 1]); sm = np.exp(np.clip(t['lin_val'][i, 1] - lse, -20, 0))
                for r in range(1, 3):
                    Xr.append([1.0, logit(float(sm[r])), logit(cf), max(0.0, float(t['lin_val'][i, 1, 0] - t['lin_val'][i, 1, r])), float(r==1)])
                    yr.append(1.0 if int(t['lin_id'][i, 1, r]) == int(ids[pos + 2]) else 0.0)
    d_top1[n] = (np.array(X1), np.array(y1))
    d_run[n]  = (np.array(Xr), np.array(yr))

w1_lopo, wr_lopo = {}, {}
for hold in names:
    w1_lopo[hold] = fit_logreg(np.vstack([d_top1[n][0] for n in names if n != hold]),
                               np.concatenate([d_top1[n][1] for n in names if n != hold]))
    wr_lopo[hold] = fit_logreg(np.vstack([d_run[n][0] for n in names if n != hold]),
                               np.concatenate([d_run[n][1] for n in names if n != hold]))

# Check calibration of runner-up P(b1) on PROSE!
preds_r1, ys_r1 = [], []
for n in PROSE:
    X, y = d_run[n]
    m = X[:, 4] > 0.5 # r == 1
    p = sig(X[m] @ wr_lopo[n])
    preds_r1.append(p); ys_r1.append(y[m])
pr = np.concatenate(preds_r1); yr = np.concatenate(ys_r1)
print("PROSE r=1 calibration:")
for lo, hi in [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.0)]:
    m = (pr >= lo) & (pr < hi)
    if m.sum():
        print(f"  pred in [{lo:.1f},{hi:.1f}): n={m.sum():4d} mean_pred={pr[m].mean():.3f} emp_hit={yr[m].mean():.3f}")
print(f"  max pred P(r1)={pr.max():.3f}, frac > 0.25: {100*(pr>0.25).mean():.1f}%, frac > 0.20: {100*(pr>0.20).mean():.1f}%, frac > 0.15: {100*(pr>0.15).mean():.1f}%")

# Now test calibrated TREE6_CAL vs S1_COND across ALL curves!
CURVES = [
    ("S315_REAL", [0, 13.5, 22.0, 26.6, 32.3, 37.0, 41.5], 3.10), ("S315_HARD", [0, 16.1, 25.0, 32.0, 36.8, 42.2, 48.3], 3.10),
    ("MEGA6_CONC", [0, 12.35, 23.0, 26.0, 28.8, 31.4, 33.85], 3.34),
    ("MEGA6_FLAT", [0, 12.35, 26.0, 28.0, 30.0, 32.0, 33.85], 3.34),
    ("GOAL_LIN",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
    ("GOAL_CONC",  [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
    ("GOAL_SFLAT", [0,  6.67, 12.0, 12.6, 13.2, 13.8, 14.45], 2.20),
]

def run_both(grp, V, B):
    res = {}
    for mode in ('S1_COND', 'TREE6_CAL'):
        tt = tm = br_used = steps = 0
        for n in grp:
            t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
            w1 = w1_lopo[n]; wr = wr_lopo[n]
            p1 = lambda cf, mrg: float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*max(0.0, mrg)))
            pr_fn = lambda sm_r, cf, gap, is1: float(sig(wr[0] + wr[1]*logit(sm_r) + wr[2]*logit(cf) + wr[3]*max(0.0, gap) + wr[4]*float(is1)))
            i = 0; ema_e = 1.0; ema_t = V[1]
            while i < N:
                pos = int(a[i]); lam = ema_e / ema_t
                if mode == 'S1_COND':
                    best_k = 0; best_obj = 1.0 - lam * V[1]; ee = 1.0; prod = 1.0
                    for k in range(1, 6):
                        prod *= p1(float(t['lin_conf'][i, k-1]), float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))
                        ee += prod; obj = ee - lam * V[k+1]
                        if obj > best_obj: best_obj = obj; best_k = k
                    em = 1
                    for j in range(best_k):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                        else: break
                    dt = B + V[best_k + 1]
                else:
                    nodes = []; cum = 1.0
                    for j in range(5):
                        pj = p1(float(t['lin_conf'][i, j]), float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
                        cum *= pj; nodes.append((j-1, int(t['lin_id'][i, j, 0]), cum, False))
                    cf0 = float(t['r0_conf'][i]); lse0 = float(t['r0_lse'][i]); sm0 = np.exp(np.clip(t['r0_val'][i] - lse0, -20, 0))
                    for bi in range(3):
                        pb = pr_fn(float(sm0[bi+1]), cf0, float(t['r0_val'][i, 0] - t['r0_val'][i, bi+1]), bi==0)
                        pidx = len(nodes); nodes.append((-1, int(t['r0_id'][i, bi+1]), pb, True))
                        p2 = pb * p1(float(t['br_d1_conf'][i, bi]), float(t['br_d1_val'][i, bi, 0] - t['br_d1_val'][i, bi, 1]))
                        pidx2 = len(nodes); nodes.append((pidx, int(t['br_d1_id'][i, bi, 0]), p2, True))
                        if bi < 2:
                            p3 = p2 * p1(float(t['br_d2_conf'][i, bi]), float(t['br_d2_val'][i, bi, 0] - t['br_d2_val'][i, bi, 1]))
                            nodes.append((pidx2, int(t['br_d2_id'][i, bi, 0]), p3, True))
                    cf1 = float(t['lin_conf'][i, 1]); lse1 = float(t['lin_lse'][i, 1]); sm1 = np.exp(np.clip(t['lin_val'][i, 1] - lse1, -20, 0))
                    pf1 = nodes[0][2] * pr_fn(float(sm1[1]), cf1, float(t['lin_val'][i, 1, 0] - t['lin_val'][i, 1, 1]), True)
                    fidx = len(nodes); nodes.append((0, int(t['lin_id'][i, 1, 1]), pf1, True))
                    nodes.append((fidx, int(t['f1_d2_id'][i, 0]), pf1 * p1(float(t['f1_d2_conf'][i]), float(t['f1_d2_val'][i, 0] - t['f1_d2_val'][i, 1])), True))
                    sel = []; sel_s = set(); best_m = 1; best_obj = 1.0 - lam * V[1]; ee = 1.0
                    for _ in range(5):
                        bi_ = -1; bp_ = -1.0
                        for idx, (par, tok, P, _) in enumerate(nodes):
                            if idx in sel_s or (par != -1 and par not in sel_s): continue
                            if P > bp_: bp_ = P; bi_ = idx
                        if bi_ < 0: break
                        sel.append(bi_); sel_s.add(bi_); ee += bp_
                        m = 1 + len(sel); obj = ee - lam * V[m]
                        if obj > best_obj: best_obj = obj; best_m = m
                    sel = sel[:best_m - 1]
                    if any(nodes[idx][3] for idx in sel): br_used += 1
                    cur_p = -1; acc = 0
                    while True:
                        gt = int(ids[pos + 1 + acc]); nxt = -1
                        for idx in sel:
                            if nodes[idx][0] == cur_p and nodes[idx][1] == gt: nxt = idx; break
                        if nxt < 0: break
                        acc += 1; cur_p = nxt
                    em = 1 + acc; dt = B + V[best_m]
                ema_e = 0.92 * ema_e + 0.08 * em; ema_t = 0.92 * ema_t + 0.08 * dt
                tt += em; tm += dt; steps += 1; i += em
        res[mode] = (1000.0 * tt / tm, tt / steps, br_used, steps)
    return res

print("\n=== CALIBRATED TREE6 vs S1_COND (PROSE, 6 prompts) ===")
for cname, V, B in CURVES:
    r = run_both(PROSE, V, B)
    s1, t6 = r['S1_COND'], r['TREE6_CAL']
    print(f"{cname:11s} | S1={s1[0]:6.2f} ({s1[1]:.2f} t/s) | TREE6={t6[0]:6.2f} ({t6[1]:.2f} t/s, br={t6[2]:3d}/{t6[3]:3d}) | delta={t6[0]-s1[0]:+5.2f} ({100*(t6[0]/s1[0]-1):+4.1f}%)")
