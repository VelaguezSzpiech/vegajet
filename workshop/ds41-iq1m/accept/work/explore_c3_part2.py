#!/usr/bin/env python3
"""Test:
1. Exact Optimal Subtree DP (exact dynamic programming over connected rooted subtrees of size 1..6)
   vs Greedy Tree vs Linear S1, combined with Pre-Draft Skip, across S315, MEGA6, MEGA7+flat, GOAL!
2. Markov bias weight alpha sweep (base + alpha * bias) on real prose1..6 + code1..2 xraw!
3. Conditional accuracy decay across slots 0..4 and upper-bound tree capacity (M=6).
"""
import math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

R = Path('/srv/dev/projects/ds41-iq1m')
O = Path('/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41')
sys.path[:0] = [str(R / 'iq1s/src/tools'), str(O)]
from ram_t1_weights import Weights
import dspark_ref as ref

torch.set_num_threads(4)
torch.set_grad_enabled(False)

traces = torch.load(R / 'accept/work/cache/all16_traces.pt', weights_only=False)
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

# === 1. Exact Optimal Subtree DP vs Greedy Tree vs S1 (on all 16 captures) ===
# Fit LOPO w1 and wr
d_top1, d_run = {}, {}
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

w1_lopo = {h: fit_logreg(np.vstack([d_top1[n][0] for n in names if n != h]), np.concatenate([d_top1[n][1] for n in names if n != h])) for h in names}
wr_lopo = {h: fit_logreg(np.vstack([d_run[n][0] for n in names if n != h]), np.concatenate([d_run[n][1] for n in names if n != h])) for h in names}

# Exact tree DP: given rooted tree (root=0, nodes 1..M with parent p[u] < u and reach prob P[u]),
# compute for each size k in 0..5 the MAXIMUM sum of P[u] over all connected subtrees containing root of size 1+k!
def exact_subtree_dp(nodes, max_k=5):
    # nodes: list of (par_in_nodes_or_-1, tok, P)
    n = len(nodes)
    # Build children lists (shift indices by +1 so root=0, node i -> i+1)
    ch = [[] for _ in range(n + 1)]
    prob = [0.0] * (n + 1)
    for i, (par, tok, P) in enumerate(nodes):
        ch[par + 1].append(i + 1)
        prob[i + 1] = P
    # dp[u][sz] = (best_val, mask_bitfield) for connected subtree rooted at u of size sz (1..max_k+1)
    dp = [{} for _ in range(n + 1)]
    for u in range(n, -1, -1):
        cur = {1: (prob[u], (1 << u) if u > 0 else 0)}
        for c in ch[u]:
            nxt = dict(cur)
            for s1, (v1, m1) in cur.items():
                for s2, (v2, m2) in dp[c].items():
                    if s1 + s2 <= max_k + 1:
                        nv = v1 + v2
                        if (s1 + s2) not in nxt or nv > nxt[s1 + s2][0]:
                            nxt[s1 + s2] = (nv, m1 | m2)
            cur = nxt
        dp[u] = cur
    # Return best[m] = (exp_emitted = 1 + val, list_of_node_indices) for m = 1..max_k+1
    out = {}
    for m, (val, mask) in dp[0].items():
        sel = [i for i in range(n) if (mask >> (i + 1)) & 1]
        out[m] = (1.0 + val, sel)
    return out

def build_nodes(t, i, w1, wr):
    p1 = lambda cf, mrg: float(sig(w1[0] + w1[1]*logit(cf) + w1[2]*max(0.0, mrg)))
    pr = lambda sm_r, cf, gap, is1: float(sig(wr[0] + wr[1]*logit(sm_r) + wr[2]*logit(cf) + wr[3]*max(0.0, gap) + wr[4]*float(is1)))
    nodes = []; cum = 1.0
    for j in range(5):
        pj = p1(float(t['lin_conf'][i, j]), float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1]))
        cum *= pj; nodes.append((j-1, int(t['lin_id'][i, j, 0]), cum))
    cf0 = float(t['r0_conf'][i]); lse0 = float(t['r0_lse'][i]); sm0 = np.exp(np.clip(t['r0_val'][i] - lse0, -20, 0))
    for bi in range(3):
        pb = pr(float(sm0[bi+1]), cf0, float(t['r0_val'][i, 0] - t['r0_val'][i, bi+1]), bi==0)
        pidx = len(nodes); nodes.append((-1, int(t['r0_id'][i, bi+1]), pb))
        p2 = pb * p1(float(t['br_d1_conf'][i, bi]), float(t['br_d1_val'][i, bi, 0] - t['br_d1_val'][i, bi, 1]))
        pidx2 = len(nodes); nodes.append((pidx, int(t['br_d1_id'][i, bi, 0]), p2))
        if bi < 2:
            p3 = p2 * p1(float(t['br_d2_conf'][i, bi]), float(t['br_d2_val'][i, bi, 0] - t['br_d2_val'][i, bi, 1]))
            pidx3 = len(nodes); nodes.append((pidx2, int(t['br_d2_id'][i, bi, 0]), p3))
            if bi == 0:
                p4 = p3 * p1(float(t['br_d3_conf'][i]), 1.0)
                nodes.append((pidx3, int(t['br_d3_id'][i]), p4))
    cf1 = float(t['lin_conf'][i, 1]); lse1 = float(t['lin_lse'][i, 1]); sm1 = np.exp(np.clip(t['lin_val'][i, 1] - lse1, -20, 0))
    pf1 = nodes[0][2] * pr(float(sm1[1]), cf1, float(t['lin_val'][i, 1, 0] - t['lin_val'][i, 1, 1]), True)
    fidx = len(nodes); nodes.append((0, int(t['lin_id'][i, 1, 1]), pf1))
    p_f1d2 = pf1 * p1(float(t['f1_d2_conf'][i]), float(t['f1_d2_val'][i, 0] - t['f1_d2_val'][i, 1]))
    fidx2 = len(nodes); nodes.append((fidx, int(t['f1_d2_id'][i, 0]), p_f1d2))
    nodes.append((fidx2, int(t['f1_d3_id'][i]), p_f1d2 * p1(float(t['f1_d3_conf'][i]), 1.0)))
    # Fork at depth 2: a1->a2->alt3->f2d3
    cf2 = float(t['lin_conf'][i, 2]); lse2 = float(t['lin_lse'][i, 2]); sm2 = np.exp(np.clip(t['lin_val'][i, 2] - lse2, -20, 0))
    pf2 = nodes[1][2] * pr(float(sm2[1]), cf2, float(t['lin_val'][i, 2, 0] - t['lin_val'][i, 2, 1]), True)
    f2idx = len(nodes); nodes.append((1, int(t['lin_id'][i, 2, 1]), pf2))
    nodes.append((f2idx, int(t['f2_d3_id'][i, 0]), pf2 * p1(float(t['f2_d3_conf'][i]), float(t['f2_d3_val'][i, 0] - t['f2_d3_val'][i, 1]))))
    return nodes

def eval_tree(nodes, sel, ids, pos):
    cur = -1; acc = 0
    while True:
        gt = int(ids[pos + 1 + acc]); nxt = -1
        for idx in sel:
            if nodes[idx][0] == cur and nodes[idx][1] == gt: nxt = idx; break
        if nxt < 0: break
        acc += 1; cur = nxt
    return 1 + acc

# Fixed M=6 comparison: Linear D5 vs Exact-DP Tree6 (same 6 rows!)
print("=== FIXED M=6 (SAME 6 VERIFY ROWS): LINEAR D5 vs EXACT-DP TREE6 ===", flush=True)
for gname, grp in [('PROSE', PROSE), ('CODE', CODE), ('THINK', THINK)]:
    lin_u = []; dp_u = []; lin_st = lin_tk = dp_st = dp_tk = 0
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5; w1 = w1_lopo[n]; wr = wr_lopo[n]
        sels = []
        for i in range(N):
            nodes = build_nodes(t, i, w1, wr)
            dp = exact_subtree_dp(nodes, 5)
            sel = dp[6][1]
            sels.append((nodes, sel))
            # linear
            em_l = 1
            for j in range(5):
                if int(t['lin_id'][i, j, 0]) == int(ids[int(a[i]) + 1 + j]): em_l += 1
                else: break
            lin_u.append(em_l)
            dp_u.append(eval_tree(nodes, sel, ids, int(a[i])))
        i = 0
        while i < N:
            em = 1
            for j in range(5):
                if int(t['lin_id'][i, j, 0]) == int(ids[int(a[i]) + 1 + j]): em += 1
                else: break
            lin_tk += em; lin_st += 1; i += em
        i = 0
        while i < N:
            nodes, sel = sels[i]
            em = eval_tree(nodes, sel, ids, int(a[i]))
            dp_tk += em; dp_st += 1; i += em
    print(f"  {gname:5s}: unif D5={np.mean(lin_u):.3f} -> DP-TREE6={np.mean(dp_u):.3f} (+{100*(np.mean(dp_u)/np.mean(lin_u)-1):.1f}%) | seq D5={lin_tk/lin_st:.3f} -> DP-TREE6={dp_tk/dp_st:.3f} (+{100*((dp_tk/dp_st)/(lin_tk/lin_st)-1):.1f}%)", flush=True)

# Now RR adaptive Exact-DP Tree6 (with and without SKIP) across MEGA6, MEGA7+flat, GOAL curves!
W_PRE = np.array([
    [1.0203, 0.2771, 0.1418, 0.2771, -0.5362],
    [0.9325, 0.6125, 0.0842, 0.0123, -0.4333],
    [0.8361, 0.5407, 0.0662, 0.0248, -0.2768],
])
def opt_G(probs, V, lam):
    base = 1.0 - lam * V[1]; best = base; ee = 1.0; pr = 1.0
    for k in range(1, 6):
        pr *= probs[k-1]; ee += pr; u = ee - lam * V[k+1]
        if u > best: best = u
    return max(0.0, best - base)

CURVES = [
    ("S315_PROSE",   [0, 13.50, 22.00, 26.60, 32.30, 37.00, 41.50], 3.10),
    ("MEGA6_CONC",   [0, 10.52, 18.50, 21.30, 24.00, 26.60, 29.05], 2.90),
    ("MEGA7_FLAT",   [0, 10.20, 16.50, 18.00, 19.50, 21.00, 22.50], 2.40),
    ("GOAL_CONC",    [0,  6.67, 11.20, 12.10, 12.90, 13.70, 14.45], 2.20),
    ("GOAL_SFLAT",   [0,  6.67, 12.00, 12.60, 13.20, 13.80, 14.45], 2.20),
    ("GOAL_LIN",     [0,  6.67,  8.80, 10.30, 11.70, 13.10, 14.45], 2.20),
]

print("\n=== ADAPTIVE RR: S1 vs SKIP vs DP-TREE6 vs SKIP+DP-TREE6 (PROSE / CODE / THINK) ===", flush=True)
for cname, V, B in CURVES:
    row = []
    for lbl, use_skip, use_dp in [('S1', False, False), ('SKIP', True, False), ('DP-T6', False, True), ('SKIP+DP', True, True)]:
        res = []
        for grp in (PROSE, CODE, THINK):
            tt = tm = 0.0
            for n in grp:
                t = traces[n]; ids = t['ids']; a = t['a']; N = len(a) - 5
                w1 = w1_lopo[n]; wr = wr_lopo[n]
                i = 0; ema_e = 1.0; ema_t = V[1]; last_fi = -99
                while i < N:
                    pos = int(a[i]); lam = max(1.0 / V[1], ema_e / ema_t)
                    do_skip = False
                    lag = i - last_fi
                    if use_skip and 1 <= lag <= 4 and last_fi >= 0:
                        cf0 = float(t['lin_conf'][last_fi, lag])
                        zs = [float(np.dot(W_PRE[s], [1.0, logit(float(t['lin_conf'][last_fi, min(4, lag+s)])),
                                                      max(0.0, float(t['lin_val'][last_fi, min(4, lag+s), 0] - t['lin_val'][last_fi, min(4, lag+s), 1])),
                                                      logit(cf0), float(lag==1)])) for s in range(3)]
                        zs += [zs[2], zs[2]]
                        eg = 0.5 * opt_G([float(sig(z+0.65)) for z in zs], V, lam) + 0.5 * opt_G([float(sig(z-0.65)) for z in zs], V, lam)
                        if eg < lam * B: do_skip = True
                    if do_skip:
                        em = 1; dt = V[1]
                    elif not use_dp:
                        bk = 0; bu = 1.0 - lam * V[1]; ee = 1.0; pr = 1.0
                        for k in range(1, 6):
                            pr *= float(sig(w1[0] + w1[1]*logit(float(t['lin_conf'][i, k-1])) + w1[2]*max(0.0, float(t['lin_val'][i, k-1, 0] - t['lin_val'][i, k-1, 1]))))
                            ee += pr; u = ee - lam * V[k+1]
                            if u > bu: bu = u; bk = k
                        em = 1
                        for j in range(bk):
                            if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]): em += 1
                            else: break
                        dt = B + V[bk + 1]; last_fi = i
                    else:
                        nodes = build_nodes(t, i, w1, wr)
                        dp = exact_subtree_dp(nodes, 5)
                        bm = 1; bu = 1.0 - lam * V[1]; bsel = []
                        for m, (ee, sel) in dp.items():
                            u = ee - lam * V[m]
                            if u > bu: bu = u; bm = m; bsel = sel
                        em = eval_tree(nodes, bsel, ids, pos)
                        dt = B + V[bm]; last_fi = i
                    ema_e = 0.90 * ema_e + 0.10 * em; ema_t = 0.90 * ema_t + 0.10 * dt
                    tt += em; tm += dt; i += em
            res.append(1000.0 * tt / tm)
        row.append(f"{lbl}:P={res[0]:5.1f}/C={res[1]:5.1f}/T={res[2]:5.1f}")
    print(f"  {cname:10s} | " + " | ".join(row), flush=True)

# === 2. Markov bias scaling alpha sweep on real prose1..6 (using cached xraw + output.weight + markov_head) ===
print("\n=== MARKOV BIAS SCALING ALPHA SWEEP (prose1..6, exact head) ===", flush=True)
t0 = time.time()
W = Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s', str(R / 'iq1s/work/cpu/decode.so'))
ck = ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
nw = ck.get('mtp.2.norm.weight').float()
me = ck.get('mtp.2.markov_head.embed.weight').float()
mh = ck.get('mtp.2.markov_head.head.weight').float()

# Compute base logits for prose1..6 (6 * ~155 * 5 = ~4650 rows -> ~10 seconds!)
raws = [torch.from_numpy(np.load(R / f'accept/work/cache/{n}_xraw.npy')) for n in PROSE]
norms = [ref.rms(r.view(-1, 5120), nw, 1e-20) for r in raws]
xn_cat = torch.cat(norms, 0)
base_cat = torch.empty(len(xn_cat), 129280, dtype=torch.float32)
for i in range(0, 129280, 8192):
    m = min(8192, 129280 - i)
    base_cat[:, i:i + m] = F.linear(xn_cat, W.read('output.weight', i, m))
del norms, xn_cat
print(f"  Computed base logits for all 6 prose prompts in {time.time()-t0:.1f}s", flush=True)

for alpha in (0.0, 0.5, 0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.25, 1.5):
    u_top1 = []; u_em = []; seq_tk = seq_st = 0
    off = 0
    for idx, n in enumerate(PROSE):
        t = traces[n]; ids = torch.from_numpy(t['ids']).long(); a = torch.from_numpy(t['a']).long(); A = len(a)
        base = base_cat[off:off + A * 5].view(A, 5, 129280); off += A * 5
        pred = torch.empty(A, 5, dtype=torch.long)
        prev = ids[a]
        for j in range(5):
            sc = base[:, j] + alpha * (me[prev] @ mh.T) if alpha != 0.0 else base[:, j]
            prev = sc.argmax(-1)
            pred[:, j] = prev
        truth = ids[a[:, None] + torch.arange(1, 6)]
        ok = (pred == truth).long().cumprod(1)
        u_top1.append(ok[:, 0].float().mean().item())
        u_em.append((1 + ok.sum(1).float()).mean().item())
        # sequential
        i = 0; N = A - 5
        while i < N:
            em = 1 + int(ok[i].sum().item())
            seq_tk += em; seq_st += 1; i += em
    print(f"  alpha={alpha:4.2f} | PROSE top1={100*np.mean(u_top1):5.2f}% | unif_em={np.mean(u_em):.3f} | seq_em={seq_tk/seq_st:.3f}", flush=True)
