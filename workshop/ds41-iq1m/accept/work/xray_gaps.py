import math, torch, numpy as np

traces = torch.load('/srv/dev/projects/ds41-iq1m/accept/work/cache/all16_traces.pt', weights_only=False)
names = sorted(traces.keys())
PROSE = [n for n in names if n.startswith('prose') and not n.endswith('t')]
CODE  = [n for n in names if n.startswith('code')  and not n.endswith('t')]
THINK = [n for n in names if n.endswith('t')]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
def logit(p): p = np.clip(p, 1e-4, 1.0 - 1e-4); return np.log(p / (1.0 - p))

# 1. Exact Oracle Ceilings + S1 gap breakdown across linear AND concave V[1..6] curves!
CURVES = [
    ("MEGA6_LIN",  [0, 12.35, 17.5, 21.6, 25.7, 29.8, 33.85], 3.34),
    ("MEGA6_CONC", [0, 12.35, 23.0, 26.0, 28.8, 31.4, 33.85], 3.34),
    ("MEGA6_FLAT", [0, 12.35, 26.0, 28.0, 30.0, 32.0, 33.85], 3.34),
    ("GOAL_LIN",   [0,  6.67,  8.8, 10.3, 11.7, 13.1, 14.45], 2.20),
    ("GOAL_CONC",  [0,  6.67, 11.2, 12.1, 12.9, 13.7, 14.45], 2.20),
]

w1_c1 = np.array([-0.3218, 0.4766, 0.3135])

def run_oracle_and_s1(grp, V, B):
    # Measure: S1_C1 (and its time breakdown!), Oracle_Lin (pays B always, knows exact k),
    # Oracle_Lin_Skip (skips B when k=0!), Oracle_Tree6 (pays B, picks exact best 6-row tree!),
    # Tree6_SM_Concave (practical softmax tree!)
    stats = {k: [0, 0.0, 0] for k in ['S1', 'S1_k0_waste_ms', 'S1_overver_ms', 'ORC_LIN', 'ORC_LIN_SKIP', 'ORC_TREE6', 'TREE6_PRAC']}
    k_hist = np.zeros(6, dtype=int)
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
        # S1_C1
        i = 0; ema_e = 1.0; ema_t = V[1]
        while i < N:
            pos = int(a[i]); lam = ema_e / ema_t
            best_k = 0; best_obj = 1.0 - lam * V[1]; exp_e = 1.0; prod = 1.0
            for k in range(1, 6):
                cf = float(t['lin_conf'][i, k-1]); mrg = max(0.0, float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))
                prod *= float(sig(w1_c1[0] + w1_c1[1]*logit(cf) + w1_c1[2]*mrg))
                exp_e += prod; obj = exp_e - lam * V[k+1]
                if obj > best_obj: best_obj = obj; best_k = k
            em = 1
            for j in range(best_k):
                if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                else: break
            dt = B + V[best_k + 1]
            k_hist[best_k] += 1
            stats['S1'][0] += em; stats['S1'][1] += dt; stats['S1'][2] += 1
            if best_k == 0: stats['S1_k0_waste_ms'][1] += B
            if best_k > em - 1: stats['S1_overver_ms'][1] += V[best_k + 1] - V[em]
            ema_e = 0.92 * ema_e + 0.08 * em; ema_t = 0.92 * ema_t + 0.08 * dt
            i += em
        # Practical Softmax Tree6
        i = 0; ema_e = 1.0; ema_t = V[1]
        while i < N:
            pos = int(a[i]); lam = ema_e / ema_t
            # Build candidate tree nodes (a1..a5, b1->b2->b3, c1->c2, d1, a1->alt2->f1d2, a2->alt3)
            p1 = lambda cf, mrg: float(sig(w1_c1[0] + w1_c1[1]*logit(cf) + w1_c1[2]*max(0.0, mrg)))
            nodes = []; cum = 1.0; pl = []
            for j in range(5):
                pj = p1(float(t['lin_conf'][i, j]), float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
                pl.append(pj); cum *= pj
                nodes.append((j-1, int(t['lin_id'][i, j, 0]), cum))
            lse0 = float(t['r0_lse'][i]); sm0 = np.exp(np.clip(t['r0_val'][i] - lse0, -20, 0))
            sc0 = (1.0 - pl[0]) / max(1e-4, 1.0 - float(sm0[0]))
            for bi in range(3):
                pr = min(0.95, float(sm0[bi+1]) * sc0)
                pidx = len(nodes); nodes.append((-1, int(t['r0_id'][i, bi+1]), pr))
                p2 = pr * p1(float(t['br_d1_conf'][i, bi]), float(t['br_d1_val'][i, bi, 0] - t['br_d1_val'][i, bi, 1]))
                pidx2 = len(nodes); nodes.append((pidx, int(t['br_d1_id'][i, bi, 0]), p2))
                if bi < 2:
                    p3 = p2 * p1(float(t['br_d2_conf'][i, bi]), float(t['br_d2_val'][i, bi, 0] - t['br_d2_val'][i, bi, 1]))
                    nodes.append((pidx2, int(t['br_d2_id'][i, bi, 0]), p3))
            lse1 = float(t['lin_lse'][i, 1]); sm1 = np.exp(np.clip(t['lin_val'][i, 1] - lse1, -20, 0))
            sc1 = (1.0 - pl[1]) / max(1e-4, 1.0 - float(sm1[0]))
            pr1 = nodes[0][2] * min(0.95, float(sm1[1]) * sc1)
            fidx = len(nodes); nodes.append((0, int(t['lin_id'][i, 1, 1]), pr1))
            nodes.append((fidx, int(t['f1_d2_id'][i, 0]), pr1 * p1(float(t['f1_d2_conf'][i]), float(t['f1_d2_val'][i, 0] - t['f1_d2_val'][i, 1]))))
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
            em = 1 + acc; dt = B + V[best_m]
            stats['TREE6_PRAC'][0] += em; stats['TREE6_PRAC'][1] += dt; stats['TREE6_PRAC'][2] += 1
            ema_e = 0.92 * ema_e + 0.08 * em; ema_t = 0.92 * ema_t + 0.08 * dt
            i += em
        # Oracles (exact DP over i = 0..N to maximize tokens / ms, or greedy per step knowing true em)
        for okey in ('ORC_LIN', 'ORC_LIN_SKIP', 'ORC_TREE6'):
            i = 0
            while i < N:
                pos = int(a[i])
                if okey != 'ORC_TREE6':
                    true_acc = 0
                    for j in range(5):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): true_acc += 1
                        else: break
                    em = 1 + true_acc
                    if okey == 'ORC_LIN_SKIP' and true_acc == 0:
                        dt = V[1]
                    else:
                        dt = B + V[em]
                else:
                    # Oracle knows true match across a1..a5, b1->b2->b3, c1->c2, d1, a1->alt2->f1d2
                    true_acc = 0
                    for j in range(5):
                        if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): true_acc += 1
                        else: break
                    # Check rescue branches if true_acc == 0
                    if true_acc == 0:
                        for bi in range(3):
                            if int(t['r0_id'][i, bi+1]) == int(ids[pos+1]):
                                true_acc = 1
                                if int(t['br_d1_id'][i, bi, 0]) == int(ids[pos+2]):
                                    true_acc = 2
                                    if bi < 2 and int(t['br_d2_id'][i, bi, 0]) == int(ids[pos+3]):
                                        true_acc = 3
                                break
                    elif true_acc == 1:
                        if int(t['lin_id'][i, 1, 1]) == int(ids[pos+2]):
                            true_acc = 2
                            if int(t['f1_d2_id'][i, 0]) == int(ids[pos+3]): true_acc = 3
                    em = 1 + true_acc
                    dt = B + V[min(6, em + (1 if true_acc > 0 else 0))] # pay only for path + 1 extra branch slot
                stats[okey][0] += em; stats[okey][1] += dt; stats[okey][2] += 1
                i += em
    return stats, k_hist

print("=== 1. ORACLE CEILINGS & GAP BREAKDOWN (PROSE, 6 prompts) ===")
for cname, V, B in CURVES:
    st, kh = run_oracle_and_s1(PROSE, V, B)
    tps = lambda k: 1000.0 * st[k][0] / st[k][1]
    tot_ms = st['S1'][1]
    print(f"{cname:11s} | S1={tps('S1'):5.1f} | TREE6={tps('TREE6_PRAC'):5.1f} | ORC_LIN={tps('ORC_LIN'):5.1f} | ORC_SKIP={tps('ORC_LIN_SKIP'):5.1f} | ORC_T6={tps('ORC_TREE6'):5.1f} | k0_B_waste={100*st['S1_k0_waste_ms'][1]/tot_ms:.1f}% overver={100*st['S1_overver_ms'][1]/tot_ms:.1f}% k={kh.tolist()}")

# 2. Check recency / prompt+answer boost on PROSE misses (r1..r4)!
print("\n=== 2. RECENCY / CONTEXT SIGNAL ON PROSE MISSES ===")
in_ctx_r0_hit = in_ctx_r0_miss = 0
in_ctx_r1_hit = in_ctx_r1_miss = 0
rescue_by_ctx = 0; harm_by_ctx = 0
for n in PROSE:
    t = traces[n]; ids = t['ids']; a = t['a']
    for i in range(len(a)):
        pos = int(a[i])
        if pos + 5 >= len(ids): continue
        ctx = set(int(x) for x in ids[:pos+1])
        gt = int(ids[pos + 1])
        r0 = int(t['r0_id'][i, 0]); r1 = int(t['r0_id'][i, 1])
        mrg = float(t['r0_val'][i, 0] - t['r0_val'][i, 1])
        if r0 == gt:
            if r0 in ctx: in_ctx_r0_hit += 1
            if r1 in ctx and r0 not in ctx and mrg < 0.5: harm_by_ctx += 1
        elif r1 == gt:
            if r1 in ctx: in_ctx_r1_hit += 1
            if r1 in ctx and r0 not in ctx and mrg < 0.5: rescue_by_ctx += 1
print(f"PROSE tight-margin (<0.5) r1-in-ctx & r0-not-in-ctx: rescue={rescue_by_ctx}, harm={harm_by_ctx}")

# 3. Check if previous step miss (em_prev==1) or anchor properties predict next step slot-0 miss (for FREE draft skip!)
print("\n=== 3. FREE DRAFT-SKIP PREDICTABILITY (PROSE) ===")
after_miss_hit, after_hit_hit = [], []
for n in PROSE:
    t = traces[n]; ids = t['ids']; a = t['a']
    for i in range(1, len(a) - 5):
        pos_p = int(a[i-1]); pos = int(a[i])
        prev_hit = (int(t['lin_id'][i-1, 0, 0]) == int(ids[pos_p + 1]))
        cur_hit  = (int(t['lin_id'][i, 0, 0]) == int(ids[pos + 1]))
        if prev_hit: after_hit_hit.append(cur_hit)
        else: after_miss_hit.append(cur_hit)
print(f"PROSE P(slot0 hit | prev hit)={100*np.mean(after_hit_hit):.1f}% (n={len(after_hit_hit)}) vs P(slot0 hit | prev miss)={100*np.mean(after_miss_hit):.1f}% (n={len(after_miss_hit)})")
