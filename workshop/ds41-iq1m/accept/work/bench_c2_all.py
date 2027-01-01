import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
rec = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_recycle.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

def logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))

def fit_logreg(X, y, l2=1e-2, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sig(X @ w)
        g = X.T @ (p - y) + l2 * w
        H = (X.T * (p * (1.0 - p))) @ X + l2 * np.eye(X.shape[1])
        w -= np.linalg.solve(H, g)
    return w

# Fit LOPO conditional top-1, runner-up, and per-lag recycled top-1 models
top1_data, run_data = {}, {}
rec_data = {lag: {} for lag in (1, 2, 3)}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    X1, y1, Xr, yr = [], [], [], []
    for i in range(len(a)):
        pos = int(a[i])
        if pos + 5 >= len(ids): continue
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]): break
            cf = float(t['lin_conf'][i, j])
            mrg = max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
            hit = 1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0
            X1.append([1.0, logit(cf), mrg])
            y1.append(hit)
            if j == 0:
                s0 = float(t['r0_val'][i, 0])
                for r in range(1, 5):
                    gap = max(0.0, s0 - float(t['r0_val'][i, r]))
                    Xr.append([1.0, logit(cf), gap, float(r == 1), float(r == 2)])
                    yr.append(1.0 if int(t['r0_id'][i, r]) == int(ids[pos + 1]) else 0.0)
            elif j == 1:
                s0 = float(t['lin_val'][i, 1, 0])
                for r in range(1, 3):
                    gap = max(0.0, s0 - float(t['lin_val'][i, 1, r]))
                    Xr.append([1.0, logit(cf), gap, float(r == 1), float(r == 2)])
                    yr.append(1.0 if int(t['lin_id'][i, 1, r]) == int(ids[pos + 2]) else 0.0)
    top1_data[n] = (np.array(X1), np.array(y1))
    run_data[n]  = (np.array(Xr), np.array(yr))
    for lag in (1, 2, 3):
        rt = rec[n][lag]; m = 5 - lag
        XR, yR = [], []
        for idx in range(len(rt['ids'])):
            # rec[n][lag] at idx corresponds to anchor i_cur = idx + lag (from base at idx)
            pos = int(a[idx + lag])
            if pos + m >= len(ids): continue
            for j in range(m):
                if j > 0 and int(rt['ids'][idx, j-1]) != int(ids[pos + j]): break
                cf = float(rt['conf'][idx, j])
                mrg = max(0.0, float(rt['margin'][idx, j]))
                hit = 1.0 if int(rt['ids'][idx, j]) == int(ids[pos + 1 + j]) else 0.0
                XR.append([1.0, logit(cf), mrg])
                yR.append(hit)
        rec_data[lag][n] = (np.array(XR), np.array(yR))

w1_lopo, wr_lopo = {}, {}
wrec_lopo = {lag: {} for lag in (1, 2, 3)}
for hold in names:
    w1_lopo[hold] = fit_logreg(np.vstack([top1_data[n][0] for n in names if n != hold]),
                               np.concatenate([top1_data[n][1] for n in names if n != hold]))
    wr_lopo[hold] = fit_logreg(np.vstack([run_data[n][0] for n in names if n != hold]),
                               np.concatenate([run_data[n][1] for n in names if n != hold]))
    for lag in (1, 2, 3):
        wrec_lopo[lag][hold] = fit_logreg(np.vstack([rec_data[lag][n][0] for n in names if n != hold]),
                                          np.concatenate([rec_data[lag][n][1] for n in names if n != hold]))

# Build full candidate tree at anchor i for prompt n:
# Each node is (name, parent_idx_or_-1, depth_1to5, tok_id, cond_prob)
# Using ONLY features available in DSpark head without extra body calls!
def build_tree_nodes(t, i, w1, wr):
    # Precompute top1 linear probs
    p1 = lambda cf, mrg: float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*max(0.0, mrg)))
    pr = lambda cf, gap, r: float(sig(wr[0] + wr[1]*logit(cf) + wr[2]*max(0.0, gap) + wr[3]*float(r==1) + wr[4]*float(r==2)))
    nodes = [] # list of dict: parent, depth, tok, P (reach prob)
    # 0..4: linear chain a1..a5
    cum = 1.0
    for j in range(5):
        cf = float(t['lin_conf'][i, j])
        mrg = float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1])
        pj = p1(cf, mrg)
        cum *= pj
        nodes.append({'par': j - 1, 'd': j + 1, 'tok': int(t['lin_id'][i, j, 0]), 'P': cum, 'tag': f'a{j+1}'})
    # Depth-1 runner-ups b1, c1, d1, e1 (indices 5, 6, 7, 8)
    cf0 = float(t['r0_conf'][i])
    s0 = float(t['r0_val'][i, 0])
    br_idx = []
    for r in range(1, 5):
        gap = max(0.0, s0 - float(t['r0_val'][i, r]))
        pb = pr(cf0, gap, r)
        idx = len(nodes)
        nodes.append({'par': -1, 'd': 1, 'tok': int(t['r0_id'][i, r]), 'P': pb, 'tag': f'r{r}_d1'})
        br_idx.append(idx)
    # Depth-2 continuations from b1, c1, d1 (br_d1_id[i, 0..2, 0..1])
    br2_idx = []
    for bi in range(3):
        par = br_idx[bi]
        Ppar = nodes[par]['P']
        cf = float(t['br_d1_conf'][i, bi])
        mrg = float(t['br_d1_val'][i, bi, 0] - t['br_d1_val'][i, bi, 1])
        p_c = p1(cf, mrg)
        idx = len(nodes)
        nodes.append({'par': par, 'd': 2, 'tok': int(t['br_d1_id'][i, bi, 0]), 'P': Ppar * p_c, 'tag': f'b{bi+1}_d2'})
        br2_idx.append(idx)
        # Also 2nd candidate from b1
        if bi == 0:
            gap = max(0.0, float(t['br_d1_val'][i, 0, 0] - t['br_d1_val'][i, 0, 1]))
            nodes.append({'par': par, 'd': 2, 'tok': int(t['br_d1_id'][i, 0, 1]), 'P': Ppar * pr(cf, gap, 1), 'tag': 'b1_d2alt'})
    # Depth-3 continuations from b1->b2 and c1->c2 (br_d2_id[i, 0..1, 0])
    for bi in range(2):
        par = br2_idx[bi]
        Ppar = nodes[par]['P']
        cf = float(t['br_d2_conf'][i, bi])
        mrg = float(t['br_d2_val'][i, bi, 0] - t['br_d2_val'][i, bi, 1])
        idx = len(nodes)
        nodes.append({'par': par, 'd': 3, 'tok': int(t['br_d2_id'][i, bi, 0]), 'P': Ppar * p1(cf, mrg), 'tag': f'b{bi+1}_d3'})
        if bi == 0:
            # Depth-4 from b1->b2->b3
            P3 = nodes[idx]['P']
            cf3 = float(t['br_d3_conf'][i])
            nodes.append({'par': idx, 'd': 4, 'tok': int(t['br_d3_id'][i]), 'P': P3 * p1(cf3, 1.0), 'tag': 'b1_d4'})
    # Fork from a1 at depth 2: alt2_1 (r=1) and alt2_2 (r=2)
    Pa1 = nodes[0]['P']
    cf1 = float(t['lin_conf'][i, 1])
    s1 = float(t['lin_val'][i, 1, 0])
    for r in (1, 2):
        gap = max(0.0, s1 - float(t['lin_val'][i, 1, r]))
        idx = len(nodes)
        nodes.append({'par': 0, 'd': 2, 'tok': int(t['lin_id'][i, 1, r]), 'P': Pa1 * pr(cf1, gap, r), 'tag': f'a1_alt2_{r}'})
        if r == 1:
            # f1_d2 continuation from a1->alt2_1
            Pf1 = nodes[idx]['P']
            cff1 = float(t['f1_d2_conf'][i])
            mrgf1 = float(t['f1_d2_val'][i, 0] - t['f1_d2_val'][i, 1])
            idx3 = len(nodes)
            nodes.append({'par': idx, 'd': 3, 'tok': int(t['f1_d2_id'][i, 0]), 'P': Pf1 * p1(cff1, mrgf1), 'tag': 'a1_alt2_d3'})
    # Fork from a1->a2 at depth 3: alt3_1 (r=1)
    Pa2 = nodes[1]['P']
    cf2 = float(t['lin_conf'][i, 2])
    gap2 = max(0.0, float(t['lin_val'][i, 2, 0] - t['lin_val'][i, 2, 1]))
    idx_f2 = len(nodes)
    nodes.append({'par': 1, 'd': 3, 'tok': int(t['lin_id'][i, 2, 1]), 'P': Pa2 * pr(cf2, gap2, 1), 'tag': 'a2_alt3'})
    Pf2 = nodes[idx_f2]['P']
    cff2 = float(t['f2_d3_conf'][i])
    mrgf2 = float(t['f2_d3_val'][i, 0] - t['f2_d3_val'][i, 1])
    nodes.append({'par': idx_f2, 'd': 4, 'tok': int(t['f2_d3_id'][i, 0]), 'P': Pf2 * p1(cff2, mrgf2), 'tag': 'a2_alt3_d4'})
    return nodes

# Pick optimal rooted tree of size <= max_m (including root) by greedy top-P selection
# (valid connected subtree because we only pick nodes whose parent is already picked!)
def select_tree_rr(nodes, V, lam, max_m=6):
    # Iteratively pick highest-P node whose parent is already in selected (or -1)
    selected = []
    sel_set = set()
    best_m = 1
    best_obj = 1.0 - lam * V[1]
    exp_em = 1.0
    for step in range(max_m - 1):
        best_i = -1; best_P = -1.0
        for idx, nd in enumerate(nodes):
            if idx in sel_set: continue
            if nd['par'] != -1 and nd['par'] not in sel_set: continue
            if nd['P'] > best_P:
                best_P = nd['P']; best_i = idx
        if best_i < 0: break
        selected.append(best_i); sel_set.add(best_i)
        exp_em += best_P
        m = 1 + len(selected)
        obj = exp_em - lam * V[m]
        if obj > best_obj:
            best_obj = obj; best_m = m
    return selected[:best_m - 1], best_m, best_obj

def eval_tree_match(nodes, sel_indices, ids, pos):
    # Exact greedy target match along the selected tree!
    # Root is at pos. Target predicts ids[pos+1], ids[pos+2], ...
    sel_set = set(sel_indices)
    cur_par = -1
    accepted = 0
    while True:
        target_tok = int(ids[pos + 1 + accepted])
        nxt = -1
        for idx in sel_indices:
            if nodes[idx]['par'] == cur_par and nodes[idx]['tok'] == target_tok:
                nxt = idx; break
        if nxt < 0: break
        accepted += 1
        cur_par = nxt
    return 1 + accepted

# Scenarios: V[1..10], B_fresh, B_rec, C_commit_deferred
# Note: V[7..10] extrapolated linearly from M5->M6 slope
def make_V(v1_6):
    s = v1_6[6] - v1_6[5]
    return v1_6 + [v1_6[6] + s*k for k in range(1, 5)]

SCENARIOS = [
    ("MEGA6_B3.34", make_V([0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85]), 3.34, 0.25, 0.45),
    ("MEGA6_B2.20", make_V([0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85]), 2.20, 0.20, 0.35),
    ("GOAL_TGT",    make_V([0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45]), 2.20, 0.20, 0.35),
    ("GOAL_FLAT",   make_V([0,  6.67, 10.0, 11.2, 12.3, 13.4, 14.45]), 2.20, 0.20, 0.35),
    ("GOAL_B1.5",   make_V([0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45]), 1.50, 0.15, 0.25),
]

def sim_prompt(n, mode, V, B_fresh, B_rec, C_def):
    t = traces[n]; ids = t['ids']; a = t['a']
    w1_c1 = np.array([-0.3218, 0.4766, 0.3135])
    w1 = w1_lopo[n]; wr = wr_lopo[n]
    i = 0; N = len(a) - 5 # 150 token horizon
    toks = 0; ms = 0.0; steps = 0; body_calls = 0; rec_calls = 0; skip_calls = 0
    # Online RR lambda (smoothed from M1 prior)
    ema_e = 1.0; ema_t = V[1]
    # Recycled state: anchor index of last fresh body
    last_fresh_i = -99
    last_em = 2
    while i < N:
        pos = int(a[i])
        lam = ema_e / ema_t
        if mode == 'B0_RAW':
            em = 1; dt = V[1]
        elif mode == 'B1_D5':
            em = 1
            for j in range(5):
                if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                else: break
            dt = B_fresh + V[6]; body_calls += 1
        elif mode == 'B2_SHIP':
            # Shipped cldraft local ratio with stale V[1]=15.2, B=2.7
            Vs = [0, 15.2, V[2], V[3], V[4], V[5], V[6]]
            best_k = 0; best_r = 1.0 / (2.7 + Vs[1])
            exp_e = 1.0; prod = 1.0
            for k in range(1, 6):
                prod *= float(t['lin_conf'][i, k-1])
                exp_e += prod
                r = exp_e / (2.7 + Vs[k+1])
                if r > best_r: best_r = r; best_k = k
            em = 1
            for j in range(best_k):
                if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                else: break
            dt = B_fresh + V[best_k + 1]; body_calls += 1
        elif mode in ('S1_C1', 'S1_COND'):
            ww = w1_c1 if mode == 'S1_C1' else w1
            best_k = 0; best_obj = 1.0 - lam * V[1]
            exp_e = 1.0; prod = 1.0
            for k in range(1, 6):
                cf = float(t['lin_conf'][i, k-1])
                mrg = max(0.0, float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))
                prod *= float(sig(ww[0] + ww[1]*logit(cf) + ww[2]*mrg))
                exp_e += prod
                obj = exp_e - lam * V[k+1]
                if obj > best_obj: best_obj = obj; best_k = k
            em = 1
            for j in range(best_k):
                if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                else: break
            dt = B_fresh + V[best_k + 1]; body_calls += 1
        elif mode in ('C2A_TREE6_FIX', 'C2A_TREE6_RR', 'C2D_TREE8_RR', 'C2D_TREE10_RR'):
            nodes = build_tree_nodes(t, i, w1, wr)
            max_m = 6 if '6' in mode else (8 if '8' in mode else 10)
            if mode == 'C2A_TREE6_FIX':
                # Always pick 5 best nodes (M=6)
                sel, m, _ = select_tree_rr(nodes, [0.0]*12, 0.0, max_m=6)
                m = 1 + len(sel)
            else:
                sel, m, _ = select_tree_rr(nodes, V, lam, max_m=max_m)
            em = eval_tree_match(nodes, sel, ids, pos)
            dt = B_fresh + V[m]; body_calls += 1
        elif mode in ('C2B_REC_LIN', 'C2C_REC_TREE6', 'C2F_REC_SKIP'):
            # Check if we can recycle cached base[lag..4] from last_fresh_i
            lag = i - last_fresh_i
            used_rec = False
            if 1 <= lag <= 3 and last_fresh_i >= 0:
                rt = rec[n][lag]; wr_lag = wrec_lopo[lag][n]
                m_av = 5 - lag
                best_k = 0; best_obj = 1.0 - lam * V[1]
                exp_e = 1.0; prod = 1.0
                for k in range(1, m_av + 1):
                    cf = float(rt['conf'][last_fresh_i, k-1])
                    mrg = max(0.0, float(rt['margin'][last_fresh_i, k-1]))
                    prod *= float(sig(wr_lag[0] + wr_lag[1]*logit(cf) + wr_lag[2]*mrg))
                    exp_e += prod
                    obj = exp_e - lam * V[k+1]
                    if obj > best_obj: best_obj = obj; best_k = k
                # Compare net RR value of recycling (paying B_rec) vs fresh body (paying B_fresh + C_def):
                # Expected fresh RR surplus ~ 0 (by definition of equilibrium lambda!),
                # so recycle whenever (best_obj - lam * B_rec) > (0 - lam * (B_fresh + C_def))
                # Wait: even more accurately, in C2F_REC_SKIP if best_k==0 we take raw M1 for only B_rec!
                rec_val = best_obj - lam * B_rec
                # Fresh body expected value at equilibrium is 0 (E[em_fresh] - lam*(B_fresh + V_fresh) = 0),
                # Wait: we can only skip fresh if recycled actually saves time (best_k >= 1 OR C2F_REC_SKIP)!
                if (best_k >= 1 and rec_val > -lam * (B_fresh * 0.5)) or (mode == 'C2F_REC_SKIP' and rec_val > -lam * (B_fresh * 0.7)):
                    used_rec = True
                    em = 1
                    for j in range(best_k):
                        if int(rt['ids'][last_fresh_i, j]) == int(ids[pos + 1 + j]): em += 1
                        else: break
                    dt = B_rec + V[best_k + 1]; rec_calls += 1
            if not used_rec:
                # Fresh body (+ deferred commit if we recycled previously)
                extra_c = C_def if (last_fresh_i >= 0 and i - last_fresh_i > last_em) else 0.0
                if mode == 'C2C_REC_TREE6':
                    nodes = build_tree_nodes(t, i, w1, wr)
                    sel, m, _ = select_tree_rr(nodes, V, lam, max_m=6)
                    em = eval_tree_match(nodes, sel, ids, pos)
                    dt = B_fresh + extra_c + V[m]
                else:
                    best_k = 0; best_obj = 1.0 - lam * V[1]
                    exp_e = 1.0; prod = 1.0
                    for k in range(1, 6):
                        cf = float(t['lin_conf'][i, k-1])
                        mrg = max(0.0, float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))
                        prod *= float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*mrg))
                        exp_e += prod
                        obj = exp_e - lam * V[k+1]
                        if obj > best_obj: best_obj = obj; best_k = k
                    em = 1
                    for j in range(best_k):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                        else: break
                    dt = B_fresh + extra_c + V[best_k + 1]
                last_fresh_i = i; body_calls += 1
        ema_e = 0.92 * ema_e + 0.08 * em
        ema_t = 0.92 * ema_t + 0.08 * dt
        toks += em; ms += dt; steps += 1; i += em; last_em = em
    return toks, ms, steps, body_calls, rec_calls

MODES = ['B0_RAW', 'B1_D5', 'B2_SHIP', 'S1_C1', 'S1_COND', 'C2A_TREE6_FIX', 'C2A_TREE6_RR', 'C2D_TREE8_RR', 'C2B_REC_LIN', 'C2C_REC_TREE6', 'C2F_REC_SKIP']
for sname, V, Bf, Br, Cd in SCENARIOS:
    print(f"\n=== {sname} (M1={V[1]:.2f}, M6={V[6]:.2f}, Bf={Bf:.2f}, Br={Br:.2f}) ===")
    for mode in MODES:
        res = {}
        for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
            tt = tm = ts = tb = tr = 0
            for n in grp:
                t_, m_, s_, b_, r_ = sim_prompt(n, mode, V, Bf, Br, Cd)
                tt += t_; tm += m_; ts += s_; tb += b_; tr += r_
            res[gname] = (1000.0 * tt / tm, tt / ts, tb, tr)
        p_tps, p_ts, p_b, p_r = res['PROSE']
        c_tps, c_ts, c_b, c_r = res['CODE']
        k_tps, k_ts, _, _     = res['THINK']
        print(f"  {mode:15s} | PROSE {p_tps:6.1f} tok/s ({p_ts:.2f} t/s, body={p_b:3d} rec={p_r:3d}) | CODE {c_tps:6.1f} ({c_ts:.2f}) | THINK {k_tps:6.1f} ({k_ts:.2f})")
