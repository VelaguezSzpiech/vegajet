import math, struct, torch, numpy as np
from pathlib import Path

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

# Load TRUE target pre-draft h norm and tap norms directly from iq1s/work/caps/*.cap (100% pre-draft!)
h_norms = {}; tap_norms = {}
for n in names:
    b = (Path('/srv/dev/projects/ds41-iq1m/iq1s/work/caps') / f'{n}.cap').read_bytes()
    nt, np_ = struct.unpack('<2I', b[:8])
    o = 8
    for k, dt, sh in (('ids','i4',(nt,)), ('top','i4',(nt,)), ('picks','i4',(nt,3,512)),
                      ('h','f4',(nt,5120)), ('win','f4',(nt,3,512)), ('glob','f4',(nt,512)),
                      ('taps','f4',(nt,3,5120))):
        c = int(np.prod(sh))
        if k == 'h':
            h = np.frombuffer(b, dt, c, o).reshape(sh)
            h_norms[n] = np.linalg.norm(h, axis=1)
        elif k == 'taps':
            tp = np.frombuffer(b, dt, c, o).reshape(sh)
            tap_norms[n] = np.linalg.norm(tp, axis=2) # (nt, 3)
        o += c * 4

# 1. Check LOPO predictive power of TRUE target h_norm / tap_norms BEFORE DSpark!
for label, grp in [('PROSE', PROSE), ('CODE', CODE)]:
    d_h = {}
    for n in names:
        t = traces[n]; ids = t['ids']; a = t['a']; hn = h_norms[n]; tn = tap_norms[n]
        Xh, y = [], []
        for i in range(len(a) - 5):
            pos = int(a[i])
            hit0 = 1.0 if int(t['lin_id'][i, 0, 0]) == int(ids[pos + 1]) else 0.0
            Xh.append([1.0, float(hn[pos])/100.0, float(tn[pos,0])/100.0, float(tn[pos,1])/100.0, float(tn[pos,2])/100.0])
            y.append(hit0)
        d_h[n] = (np.array(Xh), np.array(y))
    ps, ys = [], []
    for h in grp:
        w = fit_logreg(np.vstack([d_h[n][0] for n in names if n != h]), np.concatenate([d_h[n][1] for n in names if n != h]))
        ps.append(sig(d_h[h][0] @ w)); ys.append(d_h[h][1])
    ps = np.concatenate(ps); ys = np.concatenate(ys)
    b0 = np.var(ys); b = np.mean((ps - ys)**2)
    print(f"{label:5s} TRUE target h+taps norms LOPO Brier: {b0:.4f} -> {b:.4f} (R2={1-b/b0:.4f})")

# 2. Test C2-SKIP (using ONLY zero-cost prev_conf[lag..4] + prev_margin[lag..4] + rolling prompt hit-rate!)
#    AND test C2-SKIP + TREE6 combined!
# Wait: notice earlier `test_predraft_skip.py` ONLY skipped when `1 <= lag <= 4`!
# What if we ALSO include `rolling_k0_rate` / `rolling_hit0_rate` (so if a prompt is hard prose where
# even average steps fall back to k=0, or after consecutive misses, we can skip at ANY lag)?!
# Wait: let's keep it principled:
#   - When 1 <= lag <= 4: predict p_pre[0..2] from prev_conf[lag..4] & prev_margin[lag..4] (ZERO COST!)
#   - When lag > 4 (e.g. just skipped!): predict p_pre[0..2] from rolling EMA of this prompt's slot-0/1/2 hit rate?
#     NO! If you skip on rolling EMA alone, once you start skipping you'd skip forever! You only skip when lag<=4 (max 1-4 consecutive skips, then re-probe fresh DSpark!).
#   WAIT A SECOND! That's SO CLEAN AND SAFE: when `1 <= lag <= 4`, `prev_conf[lag..4]` and `prev_margin[lag..4]` are LITERALLY the cached forecasts for the upcoming positions `i+1..i+3`, and at `lag == 5` you AUTOMATICALLY refresh with a fresh DSpark call so it can NEVER get stuck skipping!!

# Fit LOPO fresh w1, runner-up wr, and pre-draft slot predictors (ONLY prev_conf & prev_margin, 0 leak!)
d_top1, d_run = {}, {}
pre_slot = {s: {} for s in range(3)}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    X1, y1, Xr, yr = [], [], [], []
    for i in range(len(a) - 5):
        pos = int(a[i])
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]): break
            cf = float(t['lin_conf'][i, j]); mg = max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
            X1.append([1.0, logit(cf), mg]); y1.append(1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0)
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
    d_top1[n] = (np.array(X1), np.array(y1)); d_run[n] = (np.array(Xr), np.array(yr))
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
                cf_0 = float(t['lin_conf'][idx, lag]); mg_0 = max(0.0, float(t['lin_val'][idx, lag, 0] - t['lin_val'][idx, lag, 1]))
                rem_cf = float(np.mean(t['lin_conf'][idx, lag:]))
                Xp.append([1.0, logit(cf_m), mg_m, logit(cf_0), mg_0, logit(rem_cf), float(lag==1), float(lag>=3)])
                yp.append(1.0 if int(t['lin_id'][ic, s, 0]) == int(ids[pos + 1 + s]) else 0.0)
        pre_slot[s][n] = (np.array(Xp), np.array(yp))

w1_lopo = {h: fit_logreg(np.vstack([d_top1[n][0] for n in names if n != h]), np.concatenate([d_top1[n][1] for n in names if n != h])) for h in names}
wr_lopo = {h: fit_logreg(np.vstack([d_run[n][0] for n in names if n != h]), np.concatenate([d_run[n][1] for n in names if n != h])) for h in names}
wp_lopo = {s: {h: fit_logreg(np.vstack([pre_slot[s][n][0] for n in names if n != h]), np.concatenate([pre_slot[s][n][1] for n in names if n != h])) for h in names} for s in range(3)}

# Also print pooled pre_slot weights so we can inspect them!
for s in range(3):
    wp_all = fit_logreg(np.vstack([pre_slot[s][n][0] for n in names]), np.concatenate([pre_slot[s][n][1] for n in names]))
    print(f"Pooled pre_slot[{s}] weights: {np.round(wp_all, 3)}")

CURVES = [
    ("MEGA6_LIN",  [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 3.34),
    ("MEGA6_CONC", [0, 12.35, 23.0, 26.0, 28.8, 31.4, 33.85], 3.34),
    ("MEGA6_FLAT", [0, 12.35, 26.0, 28.0, 30.0, 32.0, 33.85], 3.34),
    ("GOAL_LIN",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
    ("GOAL_CONC",  [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
    ("GOAL_SFLAT", [0,  6.67, 12.0, 12.6, 13.2, 13.8, 14.45], 2.20),
]

def sim_mode(grp, V, B, use_skip, use_tree, alpha=0.85):
    tt = tm = skips = steps = 0
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
        w1 = w1_lopo[n]; wr = wr_lopo[n]
        p1 = lambda cf, mrg: float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*max(0.0, mrg)))
        pr_fn = lambda sm_r, cf, gap, is1: float(sig(wr[0] + wr[1]*logit(sm_r) + wr[2]*logit(cf) + wr[3]*max(0.0, gap) + wr[4]*float(is1)))
        i = 0; ema_e = 1.0; ema_t = V[1]; last_fi = -99
        while i < N:
            pos = int(a[i]); lam = ema_e / ema_t
            do_skip = False
            lag = i - last_fi
            if use_skip and 1 <= lag <= 4 and last_fi >= 0:
                cf_0 = float(t['lin_conf'][last_fi, lag]); mg_0 = max(0.0, float(t['lin_val'][last_fi, lag, 0] - t['lin_val'][last_fi, lag, 1]))
                rem_cf = float(np.mean(t['lin_conf'][last_fi, lag:]))
                pp = []
                for s in range(3):
                    jm = min(4, lag + s)
                    cf_m = float(t['lin_conf'][last_fi, jm]); mg_m = max(0.0, float(t['lin_val'][last_fi, jm, 0] - t['lin_val'][last_fi, jm, 1]))
                    fv = [1.0, logit(cf_m), mg_m, logit(cf_0), mg_0, logit(rem_cf), float(lag==1), float(lag>=3)]
                    pp.append(float(sig(np.dot(wp_lopo[s][n], fv))))
                pp += [pp[2], pp[2]]
                best_obj = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                for k in range(1, 6):
                    pr *= pp[k - 1]; ee += pr
                    obj = ee - lam * V[k + 1]
                    if obj > best_obj: best_obj = obj
                G = best_obj - (1.0 - lam * V[1])
                if G < alpha * lam * B:
                    do_skip = True
            if do_skip:
                em = 1; dt = V[1]; skips += 1
            elif not use_tree:
                best_k = 0; best_obj = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                for k in range(1, 6):
                    pr *= p1(float(t['lin_conf'][i, k-1]), float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))
                    ee += pr; obj = ee - lam * V[k+1]
                    if obj > best_obj: best_obj = obj; best_k = k
                em = 1
                for j in range(best_k):
                    if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                dt = B + V[best_k + 1]; last_fi = i
            else:
                nodes = []; cum = 1.0
                for j in range(5):
                    pj = p1(float(t['lin_conf'][i, j]), float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
                    cum *= pj; nodes.append((j-1, int(t['lin_id'][i, j, 0]), cum))
                cf0 = float(t['r0_conf'][i]); lse0 = float(t['r0_lse'][i]); sm0 = np.exp(np.clip(t['r0_val'][i] - lse0, -20, 0))
                for bi in range(3):
                    pb = pr_fn(float(sm0[bi+1]), cf0, float(t['r0_val'][i, 0] - t['r0_val'][i, bi+1]), bi==0)
                    pidx = len(nodes); nodes.append((-1, int(t['r0_id'][i, bi+1]), pb))
                    p2 = pb * p1(float(t['br_d1_conf'][i, bi]), float(t['br_d1_val'][i, bi, 0] - t['br_d1_val'][i, bi, 1]))
                    pidx2 = len(nodes); nodes.append((pidx, int(t['br_d1_id'][i, bi, 0]), p2))
                    if bi < 2:
                        p3 = p2 * p1(float(t['br_d2_conf'][i, bi]), float(t['br_d2_val'][i, bi, 0] - t['br_d2_val'][i, bi, 1]))
                        nodes.append((pidx2, int(t['br_d2_id'][i, bi, 0]), p3))
                cf1 = float(t['lin_conf'][i, 1]); lse1 = float(t['lin_lse'][i, 1]); sm1 = np.exp(np.clip(t['lin_val'][i, 1] - lse1, -20, 0))
                pf1 = nodes[0][2] * pr_fn(float(sm1[1]), cf1, float(t['lin_val'][i, 1, 0] - t['lin_val'][i, 1, 1]), True)
                fidx = len(nodes); nodes.append((0, int(t['lin_id'][i, 1, 1]), pf1))
                nodes.append((fidx, int(t['f1_d2_id'][i, 0]), pf1 * p1(float(t['f1_d2_conf'][i]), float(t['f1_d2_val'][i, 0] - t['f1_d2_val'][i, 1]))))
                sel = []; sel_s = set(); best_m = 1; best_obj = 1.0 - lam * V[1]; ee = 1.0
                for _ in range(5):
                    bi_ = -1; bp_ = -1.0
                    for idx, (par, tok, P) in enumerate(nodes):
                        if idx in sel_s or (par != -1 and par not in sel_s): continue
                        if P > bp_: bp_ = P; bi_ = idx
                    if bi_ < 0: break
                    sel.append(bi_); sel_s.add(bi_); ee += bp_
                    m = 1 + len(sel); obj = ee - lam * V[m]
                    if obj > best_obj: best_obj = obj; best_m = m
                sel = sel[:best_m - 1]
                cur_p = -1; acc = 0
                while True:
                    gt = int(ids[pos + 1 + acc]); nxt = -1
                    for idx in sel:
                        if nodes[idx][0] == cur_p and nodes[idx][1] == gt: nxt = idx; break
                    if nxt < 0: break
                    acc += 1; cur_p = nxt
                em = 1 + acc; dt = B + V[best_m]; last_fi = i
            ema_e = 0.92 * ema_e + 0.08 * em; ema_t = 0.92 * ema_t + 0.08 * dt
            tt += em; tm += dt; steps += 1; i += em
    return 1000.0 * tt / tm, tt / steps, skips

print("\n=== HEAD-TO-HEAD: S1 vs C2-SKIP vs C2-TREE6 vs C2-SKIP+TREE6 (PROSE / CODE / THINK) ===")
for cname, V, B in CURVES:
    row = []
    for lbl, sk, tr in [('S1', False, False), ('SKIP', True, False), ('TREE6', False, True), ('SKIP+T6', True, True)]:
        pt, _, psk = sim_mode(PROSE, V, B, sk, tr, alpha=0.80)
        ct, _, _   = sim_mode(CODE,  V, B, sk, tr, alpha=0.80)
        kt, _, _   = sim_mode(THINK, V, B, sk, tr, alpha=0.80)
        row.append(f"{lbl}:P={pt:5.1f}/C={ct:5.1f}/T={kt:5.1f}")
    print(f"{cname:10s} | " + " | ".join(row))
