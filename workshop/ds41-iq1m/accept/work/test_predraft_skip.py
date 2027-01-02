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
def fit_ridge(X, y, l2=1.0):
    return np.linalg.solve(X.T @ X + l2 * np.eye(X.shape[1]), X.T @ y)

# Load xraw norms once
xnorms = {}
for n in names:
    xr = np.load(f'/srv/dev/projects/ds41-iq1m/accept/work/cache/{n}_xraw.npy')
    xnorms[n] = np.linalg.norm(xr, axis=1)

# Fit LOPO conditional top-1 model w1_lopo (same as S1_COND)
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

# Inspect predictive power of ZERO-COST CPU features available right BEFORE running DSpark at step i,
# given that the last DSpark run happened at `last_i` with `lag = i - last_i` (1 <= lag <= 4):
# Features: [1, logit(prev_conf[lag]), prev_mrg[lag], logit(prev_conf[min(4,lag+1)]), prev_em==1, lag==1, lag==2, xnorm/100]
# NOTE: prev_conf[lag] is DSpark's ALREADY-COMPUTED confidence for position `last_i + 1 + lag = i + 1`!!
# Wait: check indexing! At `last_i`, slot j predicts token `pos(last_i) + 1 + j`.
# When we advance by `em` tokens (`i = last_i + em`), the NEW next token is `pos(last_i) + em + 1` = slot `j = em` of `last_i`!!
# So for `1 <= lag <= 4`, slot `j = lag` of `last_i` predicts THE EXACT NEXT TOKEN `pos(i) + 1`!!
print("=== ZERO-COST PRE-DRAFT PREDICTABILITY BY LAG (1..4) ON PROSE ===")
for lag in (1, 2, 3, 4):
    X, y = [], []
    for n in PROSE:
        t = traces[n]; ids = t['ids']; a = t['a']
        for idx in range(len(a) - 5 - lag):
            ic = idx + lag; pos = int(a[ic])
            cf_s = float(t['lin_conf'][idx, lag])
            mrg_s = max(0.0, float(t['lin_val'][idx, lag, 0] - t['lin_val'][idx, lag, 1]))
            cf_n = float(t['lin_conf'][idx, min(4, lag + 1)]) if lag < 4 else cf_s
            hit0 = 1.0 if int(t['lin_id'][ic, 0, 0]) == int(ids[pos + 1]) else 0.0
            X.append([1.0, logit(cf_s), mrg_s, logit(cf_n)])
            y.append(hit0)
    X = np.array(X); y = np.array(y)
    w = fit_logreg(X, y); p = sig(X @ w)
    b_const = np.var(y); b_mod = np.mean((p - y)**2)
    q20 = np.percentile(p, 20); q35 = np.percentile(p, 35)
    print(f"  lag={lag}: Brier {b_const:.4f}->{b_mod:.4f} (R2={1-b_mod/b_const:.3f}) | bot20% emp={100*y[p<=q20].mean():.1f}% | bot35% emp={100*y[p<=q35].mean():.1f}%")

# Now simulate ZERO-COST PRE-DRAFT SKIP across ALL 16 captures with LOPO-trained predictor of:
#   `p_skip_worth`: direct prediction of E[fresh_RR_best_obj | pre_feats] vs raw M1 (`1 - lam*V[1]`)!
# Even cleaner & curve-independent: predict `p_hat_fresh[0..2]` from `prev_conf[lag..min(4,lag+2)]` and `prev_mrg[lag..min(4,lag+2)]`!
# Wait: for each lag in 1..4, fit LOPO predictors for:
#   - `p_fresh0` (prob fresh slot 0 hits) from `[1, logit(prev_conf[lag]), prev_mrg[lag], logit(prev_conf[min(4,lag+1)]), prev_mrg[min(4,lag+1)]]`
#   - `E_fresh_k` (expected fresh RR best surplus above raw M1 WITHOUT B: `max_k (E[em_fresh(k)] - lam*V[k+1]) - (1 - lam*V[1])`)
# Look at the exact mathematics of skipping DSpark:
#   - If we SKIP DSpark: net RR value = `1 - lam * V[1]`
#   - If we RUN  DSpark: expected net RR value = `E[max_{k in 0..5} (E[em(k)] - lam*V[k+1]) | pre] - lam * B`
#   - Define `G = max_{k in 0..5} (E[em(k)] - lam*V[k+1]) - (1 - lam*V[1]) >= 0` (the non-negative option value of running DSpark!)
#   - **SKIP DSpark IFF `E[G | pre_feats] < lam * B`!!**
#   OH!! LOOK HOW CLEAN THAT FORMULA IS!! `G >= 0` is the exact option value of drafting!

CURVES = [
    ("MEGA6_LIN",  [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 3.34),
    ("MEGA6_CONC", [0, 12.35, 23.0, 26.0, 28.8, 31.4, 33.85], 3.34),
    ("MEGA6_FLAT", [0, 12.35, 26.0, 28.0, 30.0, 32.0, 33.85], 3.34),
    ("GOAL_LIN",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
    ("GOAL_CONC",  [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
    ("DRAFT3",     [0, 26.62, 32.42, 38.84, 46.68, 50.72, 56.75], 3.34),
]

# Pre-fit LOPO models for predicting fresh slot-0, slot-1, slot-2 probabilities from prev_conf/prev_mrg (zero cost!)
# Features for lag in 1..4: [1, logit(prev_conf[lag]), prev_mrg[lag], mean_prev_conf_rem, lag==1, lag>=3]
pre_slot_data = {s: {} for s in range(3)}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    for s in range(3):
        X, y = [], []
        for lag in (1, 2, 3, 4):
            for idx in range(len(a) - 5 - lag):
                ic = idx + lag; pos = int(a[ic])
                if pos + 5 >= len(ids): continue
                # conditional on fresh prefix 0..s-1 matching
                ok = True
                for j in range(s):
                    if int(t['lin_id'][ic, j, 0]) != int(ids[pos + 1 + j]): ok = False; break
                if not ok: continue
                j_map = min(4, lag + s)
                cf_m = float(t['lin_conf'][idx, j_map])
                mg_m = max(0.0, float(t['lin_val'][idx, j_map, 0] - t['lin_val'][idx, j_map, 1]))
                cf_0 = float(t['lin_conf'][idx, lag])
                mg_0 = max(0.0, float(t['lin_val'][idx, lag, 0] - t['lin_val'][idx, lag, 1]))
                rem_cf = float(np.mean(t['lin_conf'][idx, lag:]))
                X.append([1.0, logit(cf_m), mg_m, logit(cf_0), mg_0, logit(rem_cf), float(lag==1), float(lag>=3)])
                y.append(1.0 if int(t['lin_id'][ic, s, 0]) == int(ids[pos + 1 + s]) else 0.0)
        pre_slot_data[s][n] = (np.array(X), np.array(y))

wpre_lopo = {s: {h: fit_logreg(np.vstack([pre_slot_data[s][n][0] for n in names if n != h]),
                               np.concatenate([pre_slot_data[s][n][1] for n in names if n != h])) for h in names} for s in range(3)}

# Also fit a zero-lag (no cached prev slots, e.g. after skip or e==5) predictor? No, when lag>4 we always draft!
# Wait: what about using exact option-value formula:
# Given predicted p_pre[0..2] (and p_pre[3]=p_pre[4]=p_pre[2]), compute predicted G = max_{k in 0..5} (E[em_pre(k)] - lam*V[k+1]) - (1 - lam*V[1])
# Skip drafting (0 ms!) iff G < alpha * lam * B! (Test alpha in [0.5, 0.75, 1.0, 1.25]!)
print("\n=== ZERO-COST PRE-DRAFT SKIP (C2-SKIP) ACROSS ALL 6 CURVES (LOPO) ===")
for cname, V, B in CURVES:
    for gname, grp in [('PROSE', PROSE), ('CODE', CODE)]:
        parts = []
        for alpha in (None, 0.6, 0.85, 1.0, 1.2, 1.5):
            tt = tm = skips = steps = 0
            for n in grp:
                t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5; w1 = w1_lopo[n]
                i = 0; ema_e = 1.0; ema_t = V[1]; last_fi = -99
                while i < N:
                    pos = int(a[i]); lam = ema_e / ema_t
                    do_skip = False
                    lag = i - last_fi
                    if alpha is not None and 1 <= lag <= 4 and last_fi >= 0:
                        # Predict p_pre[0..2] at ZERO GPU cost from last_fi's already-downloaded conf & margin!
                        cf_0 = float(t['lin_conf'][last_fi, lag])
                        mg_0 = max(0.0, float(t['lin_val'][last_fi, lag, 0] - t['lin_val'][last_fi, lag, 1]))
                        rem_cf = float(np.mean(t['lin_conf'][last_fi, lag:]))
                        p_pre = []
                        for s in range(3):
                            j_map = min(4, lag + s)
                            cf_m = float(t['lin_conf'][last_fi, j_map])
                            mg_m = max(0.0, float(t['lin_val'][last_fi, j_map, 0] - t['lin_val'][last_fi, j_map, 1]))
                            fv = [1.0, logit(cf_m), mg_m, logit(cf_0), mg_0, logit(rem_cf), float(lag==1), float(lag>=3)]
                            p_pre.append(float(sig(np.dot(wpre_lopo[s][n], fv))))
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
                    tt += em; tm += dt; steps += 1; i += em
            lbl = 'S1' if alpha is None else f'a={alpha:.2f}'
            parts.append(f"{lbl}:{1000*tt/tm:5.1f}(sk={skips:3d})")
        print(f"{cname:10s} {gname:5s} | " + " ".join(parts))
