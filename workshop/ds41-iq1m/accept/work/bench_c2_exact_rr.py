import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
rec = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_recycle.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
def logit(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))
def fit_logreg(X, y, l2=1e-2, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sig(X @ w)
        g = X.T @ (p - y) + l2 * w
        H = (X.T * (p * (1.0 - p))) @ X + l2 * np.eye(X.shape[1])
        w -= np.linalg.solve(H, g)
    return w

# Collect LOPO data: fresh conditional top-1, recycled conditional top-1 per lag,
# AND fresh-hit-given-recycled-features (to predict whether running fresh body beats raw M1!)
top1_data = {}
rec_data = {lag: {} for lag in (1, 2, 3)}
fresh_given_rec = {lag: {} for lag in (1, 2, 3)}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    X1, y1 = [], []
    for i in range(len(a)):
        pos = int(a[i])
        if pos + 5 >= len(ids): continue
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]): break
            cf = float(t['lin_conf'][i, j])
            mrg = max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
            X1.append([1.0, logit(cf), mrg])
            y1.append(1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0)
    top1_data[n] = (np.array(X1), np.array(y1))
    for lag in (1, 2, 3):
        rt = rec[n][lag]; m = 5 - lag
        XR, yR, XF, yF = [], [], [], []
        for idx in range(len(rt['ids'])):
            i_cur = idx + lag
            if i_cur >= len(a): break
            pos = int(a[i_cur])
            if pos + 5 >= len(ids): continue
            # Does fresh slot 0 hit at i_cur? Predict from recycled slot 0 (conf, margin)
            cf0 = float(rt['conf'][idx, 0]); mrg0 = max(0.0, float(rt['margin'][idx, 0]))
            f_hit0 = 1.0 if int(t['lin_id'][i_cur, 0, 0]) == int(ids[pos + 1]) else 0.0
            XF.append([1.0, logit(cf0), mrg0]); yF.append(f_hit0)
            for j in range(m):
                if j > 0 and int(rt['ids'][idx, j-1]) != int(ids[pos + j]): break
                cf = float(rt['conf'][idx, j]); mrg = max(0.0, float(rt['margin'][idx, j]))
                XR.append([1.0, logit(cf), mrg])
                yR.append(1.0 if int(rt['ids'][idx, j]) == int(ids[pos + 1 + j]) else 0.0)
        rec_data[lag][n] = (np.array(XR), np.array(yR))
        fresh_given_rec[lag][n] = (np.array(XF), np.array(yF))

w1_lopo = {}
wrec_lopo = {lag: {} for lag in (1, 2, 3)}
wfgr_lopo = {lag: {} for lag in (1, 2, 3)}
for hold in names:
    w1_lopo[hold] = fit_logreg(np.vstack([top1_data[n][0] for n in names if n != hold]),
                               np.concatenate([top1_data[n][1] for n in names if n != hold]))
    for lag in (1, 2, 3):
        wrec_lopo[lag][hold] = fit_logreg(np.vstack([rec_data[lag][n][0] for n in names if n != hold]),
                                          np.concatenate([rec_data[lag][n][1] for n in names if n != hold]))
        wfgr_lopo[lag][hold] = fit_logreg(np.vstack([fresh_given_rec[lag][n][0] for n in names if n != hold]),
                                          np.concatenate([fresh_given_rec[lag][n][1] for n in names if n != hold]))

# Print recycled accuracy vs fresh accuracy per lag!
for gname, grp in [("PROSE", PROSE), ("CODE", CODE)]:
    for lag in (1, 2, 3):
        hits = []; tot = 0; ems = []
        for n in grp:
            t = traces[n]; ids = t['ids']; a = t['a']; rt = rec[n][lag]; m = 5 - lag
            for idx in range(len(rt['ids'])):
                i_cur = idx + lag
                if i_cur >= len(a): break
                pos = int(a[i_cur])
                if pos + 5 >= len(ids): continue
                em = 1
                for j in range(m):
                    if int(rt['ids'][idx, j]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                ems.append(em); hits.append(em > 1); tot += 1
        print(f"Recycled lag={lag} (max_k={5-lag}) {gname:5s}: slot0_hit={100*np.mean(hits):.1f}%, mean_em={np.mean(ems):.3f}")

# Build exact softmax-calibrated tree nodes (using r0_lse / lin_lse so runner-up P(b1) is exact!)
def build_tree_softmax(t, i, w1):
    p1 = lambda cf, mrg: float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*max(0.0, mrg)))
    nodes = []
    # Linear a1..a5
    cum = 1.0
    p_lin = []
    for j in range(5):
        cf = float(t['lin_conf'][i, j])
        mrg = max(0.0, float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
        pj = p1(cf, mrg)
        p_lin.append(pj)
        cum *= pj
        nodes.append({'par': j - 1, 'd': j + 1, 'tok': int(t['lin_id'][i, j, 0]), 'P': cum})
    # Exact softmax mass split for runner-ups at depth 1:
    # P(r) = (1 - p1_a1) * softmax(r0_val[1..4])_scaled using r0_lse!
    # Actually even better: exact softmax p_sm(r) = exp(val[r] - lse), scaled by (1 - p_a1)/(1 - p_sm(0))
    lse0 = float(t['r0_lse'][i])
    sm0 = np.exp(np.clip(t['r0_val'][i] - lse0, -20.0, 0.0))
    rem_scale0 = (1.0 - p_lin[0]) / max(1e-4, 1.0 - float(sm0[0]))
    br_idx = []
    for r in range(1, 5):
        pr = min(0.95, float(sm0[r]) * rem_scale0)
        idx = len(nodes)
        nodes.append({'par': -1, 'd': 1, 'tok': int(t['r0_id'][i, r]), 'P': pr})
        br_idx.append(idx)
    # Depth-2 continuations from b1, c1, d1
    for bi in range(3):
        par = br_idx[bi]; Ppar = nodes[par]['P']
        cf = float(t['br_d1_conf'][i, bi])
        mrg = max(0.0, float(t['br_d1_val'][i, bi, 0] - t['br_d1_val'][i, bi, 1]))
        idx2 = len(nodes)
        nodes.append({'par': par, 'd': 2, 'tok': int(t['br_d1_id'][i, bi, 0]), 'P': Ppar * p1(cf, mrg)})
        if bi < 2:
            cf2 = float(t['br_d2_conf'][i, bi])
            mrg2 = max(0.0, float(t['br_d2_val'][i, bi, 0] - t['br_d2_val'][i, bi, 1]))
            nodes.append({'par': idx2, 'd': 3, 'tok': int(t['br_d2_id'][i, bi, 0]), 'P': nodes[idx2]['P'] * p1(cf2, mrg2)})
    # Fork from a1 at depth 2: alt2_1, alt2_2
    lse1 = float(t['lin_lse'][i, 1])
    sm1 = np.exp(np.clip(t['lin_val'][i, 1] - lse1, -20.0, 0.0))
    rem_scale1 = (1.0 - p_lin[1]) / max(1e-4, 1.0 - float(sm1[0]))
    for r in (1, 2):
        pr = nodes[0]['P'] * min(0.95, float(sm1[r]) * rem_scale1)
        idx = len(nodes)
        nodes.append({'par': 0, 'd': 2, 'tok': int(t['lin_id'][i, 1, r]), 'P': pr})
        if r == 1:
            cff1 = float(t['f1_d2_conf'][i])
            mrgf1 = max(0.0, float(t['f1_d2_val'][i, 0] - t['f1_d2_val'][i, 1]))
            nodes.append({'par': idx, 'd': 3, 'tok': int(t['f1_d2_id'][i, 0]), 'P': pr * p1(cff1, mrgf1)})
    # Fork from a1->a2 at depth 3: alt3
    lse2 = float(t['lin_lse'][i, 2])
    sm2 = np.exp(np.clip(t['lin_val'][i, 2] - lse2, -20.0, 0.0))
    rem_scale2 = (1.0 - p_lin[2]) / max(1e-4, 1.0 - float(sm2[0]))
    pr3 = nodes[1]['P'] * min(0.95, float(sm2[1]) * rem_scale2)
    nodes.append({'par': 1, 'd': 3, 'tok': int(t['lin_id'][i, 2, 1]), 'P': pr3})
    return nodes

# Exact best subtree of size m<=6: also try 2-node branches (b1+b2) via exact enumeration over top-8 candidates
def select_tree_rr(nodes, V, lam, max_m=6):
    # Greedy top-P with parent-included constraint is optimal when P(child) <= P(parent) (always true!)
    selected = []; sel_set = set()
    best_m = 1; best_obj = 1.0 - lam * V[1]; exp_em = 1.0
    for _ in range(max_m - 1):
        best_i = -1; best_P = -1.0
        for idx, nd in enumerate(nodes):
            if idx in sel_set: continue
            if nd['par'] != -1 and nd['par'] not in sel_set: continue
            if nd['P'] > best_P: best_P = nd['P']; best_i = idx
        if best_i < 0: break
        selected.append(best_i); sel_set.add(best_i)
        exp_em += best_P
        m = 1 + len(selected)
        obj = exp_em - lam * V[m]
        if obj > best_obj: best_obj = obj; best_m = m
    return selected[:best_m - 1], best_m, best_obj

def eval_tree_match(nodes, sel_indices, ids, pos):
    cur_par = -1; accepted = 0
    while True:
        target_tok = int(ids[pos + 1 + accepted])
        nxt = -1
        for idx in sel_indices:
            if nodes[idx]['par'] == cur_par and nodes[idx]['tok'] == target_tok:
                nxt = idx; break
        if nxt < 0: break
        accepted += 1; cur_par = nxt
    return 1 + accepted

SCENARIOS = [
    ("MEGA6_B3.34", [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 3.34, 0.25, 0.45),
    ("MEGA6_B2.20", [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 2.20, 0.20, 0.35),
    ("GOAL_TGT",    [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20, 0.20, 0.35),
    ("GOAL_FLAT",   [0,  6.67, 10.0, 11.2, 12.3, 13.4, 14.45], 2.20, 0.20, 0.35),
    ("GOAL_B1.5",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 1.50, 0.15, 0.25),
    ("DRAFT3",      [0, 26.62, 32.42, 38.84, 46.68, 50.72, 56.75], 3.34, 0.25, 0.45),
]

def sim(n, mode, V, Bf, Br, Cd):
    t = traces[n]; ids = t['ids']; a = t['a']
    w1 = w1_lopo[n]
    i = 0; N = len(a) - 5
    toks = 0; ms = 0.0; steps = 0; body = 0; recc = 0; skip = 0
    ema_e = 1.0; ema_t = V[1]
    last_fresh_i = -99; last_em = 2
    while i < N:
        pos = int(a[i]); lam = ema_e / ema_t
        if mode == 'S1_COND':
            best_k = 0; best_obj = 1.0 - lam * V[1]; exp_e = 1.0; prod = 1.0
            for k in range(1, 6):
                cf = float(t['lin_conf'][i, k-1]); mrg = max(0.0, float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))
                prod *= float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*mrg))
                exp_e += prod; obj = exp_e - lam * V[k+1]
                if obj > best_obj: best_obj = obj; best_k = k
            em = 1
            for j in range(best_k):
                if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                else: break
            dt = Bf + V[best_k + 1]; body += 1
        elif mode == 'TREE6_SM':
            nodes = build_tree_softmax(t, i, w1)
            sel, m, _ = select_tree_rr(nodes, V, lam, max_m=6)
            em = eval_tree_match(nodes, sel, ids, pos)
            dt = Bf + V[m]; body += 1
        elif mode in ('REC_EXACT_L1', 'REC_EXACT_L123', 'REC_GATE_SKIP', 'REC_PLUS_TREE6'):
            max_lag = 1 if mode == 'REC_EXACT_L1' else 3
            lag = i - last_fresh_i
            action = 'fresh'
            if 1 <= lag <= max_lag and last_fresh_i >= 0:
                rt = rec[n][lag]; wrl = wrec_lopo[lag][n]; m_av = 5 - lag
                best_k = 0; best_obj = 1.0 - lam * V[1]; exp_e = 1.0; prod = 1.0
                for k in range(1, m_av + 1):
                    cf = float(rt['conf'][last_fresh_i, k-1]); mrg = max(0.0, float(rt['margin'][last_fresh_i, k-1]))
                    prod *= float(sig(wrl[0] + wrl[1]*logit(cf) + wrl[2]*mrg))
                    exp_e += prod; obj = exp_e - lam * V[k+1]
                    if obj > best_obj: best_obj = obj; best_k = k
                # EXACT RR SURPLUS of recycling: E[em_rec] - lam*(Br + V[k+1]) > 0 (beats long-run rate!)
                rec_surplus = best_obj - lam * Br
                if best_k >= 1 and rec_surplus > 0.0:
                    action = 'rec'
                elif mode in ('REC_GATE_SKIP', 'REC_PLUS_TREE6'):
                    # Check if predicted fresh slot-0 hit prob is so low that even fresh will likely fall back to raw M1!
                    cf0 = float(rt['conf'][last_fresh_i, 0]); mrg0 = max(0.0, float(rt['margin'][last_fresh_i, 0]))
                    wfg = wfgr_lopo[lag][n]
                    p_fresh0 = float(sig(wfg[0] + wfg[1]*logit(cf0) + wfg[2]*mrg0))
                    # Threshold where fresh M=2 barely breaks even vs raw M1: p_fresh0 < lam*(V[2]-V[1])
                    # Wait: if fresh breaks even only when p_fresh0 > lam*(V[2]-V[1]), when p_fresh0 is well below, skip fresh body!
                    if p_fresh0 < 0.75 * lam * (V[2] - V[1]):
                        action = 'skip_raw'
            if action == 'rec':
                em = 1
                for j in range(best_k):
                    if int(rt['ids'][last_fresh_i, j]) == int(ids[pos + 1 + j]): em += 1
                    else: break
                dt = Br + V[best_k + 1]; recc += 1
            elif action == 'skip_raw':
                em = 1; dt = Br + V[1]; skip += 1
            else:
                extra_c = Cd if (last_fresh_i >= 0 and i - last_fresh_i > last_em) else 0.0
                if mode == 'REC_PLUS_TREE6':
                    nodes = build_tree_softmax(t, i, w1)
                    sel, m, _ = select_tree_rr(nodes, V, lam, max_m=6)
                    em = eval_tree_match(nodes, sel, ids, pos)
                    dt = Bf + extra_c + V[m]
                else:
                    best_k = 0; best_obj = 1.0 - lam * V[1]; exp_e = 1.0; prod = 1.0
                    for k in range(1, 6):
                        cf = float(t['lin_conf'][i, k-1]); mrg = max(0.0, float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))
                        prod *= float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*mrg))
                        exp_e += prod; obj = exp_e - lam * V[k+1]
                        if obj > best_obj: best_obj = obj; best_k = k
                    em = 1
                    for j in range(best_k):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                        else: break
                    dt = Bf + extra_c + V[best_k + 1]
                last_fresh_i = i; body += 1
        ema_e = 0.92 * ema_e + 0.08 * em
        ema_t = 0.92 * ema_t + 0.08 * dt
        toks += em; ms += dt; steps += 1; i += em; last_em = em
    return toks, ms, steps, body, recc, skip

MODES = ['S1_COND', 'TREE6_SM', 'REC_EXACT_L1', 'REC_EXACT_L123', 'REC_GATE_SKIP', 'REC_PLUS_TREE6']
for sname, V, Bf, Br, Cd in SCENARIOS:
    print(f"\n=== {sname} (M1={V[1]:.2f}, M6={V[6]:.2f}, Bf={Bf:.2f}, Br={Br:.2f}, Cd={Cd:.2f}) ===")
    for mode in MODES:
        res = {}
        for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
            tt = tm = ts = tb = tr = tk = 0
            for n in grp:
                t_, m_, s_, b_, r_, k_ = sim(n, mode, V, Bf, Br, Cd)
                tt += t_; tm += m_; ts += s_; tb += b_; tr += r_; tk += k_
            res[gname] = (1000.0 * tt / tm, tt / ts, tb, tr, tk)
        p_tps, p_ts, p_b, p_r, p_k = res['PROSE']
        c_tps, c_ts, c_b, c_r, c_k = res['CODE']
        k_tps, k_ts, _, _, _       = res['THINK']
        print(f"  {mode:15s} | PROSE {p_tps:6.1f} tok/s ({p_ts:.2f}, b={p_b:3d} r={p_r:3d} sk={p_k:2d}) | CODE {c_tps:6.1f} ({c_ts:.2f}, r={c_r:2d}) | THINK {k_tps:6.1f} ({k_ts:.2f})")
