import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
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

# Test richer features for conditional P(slot j matches | prefix 0..j-1 matched):
# F2 (current C1): [1, logit(conf_j), mrg_j]
# F_rich: [1, logit(conf_j), mrg_j, log1p(mrg_j), mrg23_j, p_sm_j, logit(p_sm_j), j,
#          mean_conf_chain, min_conf_prefix, next_conf, prev_mrg]
def extract_feats(t, i, j):
    cf = float(t['lin_conf'][i, j])
    v0 = float(t['lin_val'][i, j, 0]); v1 = float(t['lin_val'][i, j, 1]); v2 = float(t['lin_val'][i, j, 2])
    mrg = max(0.0, v0 - v1); mrg2 = max(0.0, v1 - v2)
    lse = float(t['lin_lse'][i, j])
    psm = float(np.exp(np.clip(v0 - lse, -20.0, 0.0)))
    mean_cf = float(np.mean(t['lin_conf'][i, :]))
    min_pre_cf = float(np.min(t['lin_conf'][i, :j+1]))
    nxt_cf = float(t['lin_conf'][i, min(4, j+1)])
    prv_mrg = max(0.0, float(t['lin_val'][i, max(0, j-1), 0] - t['lin_val'][i, max(0, j-1), 1]))
    f2 = [1.0, logit(cf), mrg]
    f_no_lse = [1.0, logit(cf), mrg, math.log1p(mrg), mrg2, float(j), float(j==0),
                logit(mean_cf), logit(min_pre_cf), logit(nxt_cf), prv_mrg]
    f_all = f_no_lse + [psm, logit(psm)]
    return f2, f_no_lse, f_all

data = {k: {} for k in ('f2', 'f_no_lse', 'f_all')}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    X2, Xnl, Xa, y = [], [], [], []
    for i in range(len(a)):
        pos = int(a[i])
        if pos + 5 >= len(ids): continue
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]): break
            f2, fnl, fa = extract_feats(t, i, j)
            X2.append(f2); Xnl.append(fnl); Xa.append(fa)
            y.append(1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0)
    data['f2'][n] = (np.array(X2), np.array(y))
    data['f_no_lse'][n] = (np.array(Xnl), np.array(y))
    data['f_all'][n] = (np.array(Xa), np.array(y))

# LOPO Brier on PROSE, CODE, THINK
w_lopo = {k: {} for k in data}
for k in data:
    for hold in names:
        X = np.vstack([data[k][n][0] for n in names if n != hold])
        y = np.concatenate([data[k][n][1] for n in names if n != hold])
        w_lopo[k][hold] = fit_logreg(X, y)

for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
    briers = {}
    for k in data:
        sq = []
        for n in grp:
            X, y = data[k][n]
            p = sig(X @ w_lopo[k][n])
            sq.append((p - y) ** 2)
        briers[k] = float(np.mean(np.concatenate(sq)))
    print(f"{gname:5s} conditional Brier: f2(conf+mrg)={briers['f2']:.4f} | f_no_lse={briers['f_no_lse']:.4f} | f_all(+lse)={briers['f_all']:.4f}")

# Check tok/s on MEGA6_LIN, MEGA6_CONC, GOAL_LIN, GOAL_CONC for f2 vs f_no_lse vs f_all
CURVES = [
    ("MEGA6_LIN",  [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 3.34),
    ("MEGA6_CONC", [0, 12.35, 23.0, 26.0, 28.8, 31.4, 33.85], 3.34),
    ("GOAL_LIN",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
    ("GOAL_CONC",  [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
]
for cname, V, B in CURVES:
    row = []
    for fk in ('f2', 'f_no_lse', 'f_all'):
        tt = tm = 0.0
        for n in PROSE:
            t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5; w = w_lopo[fk][n]
            i = 0; ema_e = 1.0; ema_t = V[1]
            while i < N:
                pos = int(a[i]); lam = ema_e / ema_t
                best_k = 0; best_obj = 1.0 - lam * V[1]; ee = 1.0; prod = 1.0
                for k in range(1, 6):
                    f2, fnl, fa = extract_feats(t, i, k - 1)
                    fv = f2 if fk == 'f2' else (fnl if fk == 'f_no_lse' else fa)
                    prod *= float(sig(np.dot(w, fv)))
                    ee += prod; obj = ee - lam * V[k+1]
                    if obj > best_obj: best_obj = obj; best_k = k
                em = 1
                for j in range(best_k):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                dt = B + V[best_k + 1]
                ema_e = 0.92 * ema_e + 0.08 * em; ema_t = 0.92 * ema_t + 0.08 * dt
                tt += em; tm += dt; i += em
        row.append(f"{fk}={1000*tt/tm:.1f}")
    print(f"PROSE {cname:11s}: " + " | ".join(row))
