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

# 1. Analyze top-K hit rates at depth 1 (r0_id[5]) and depth 2 (lin_id[:,1,0..3] given a1 hit)
for label, grp in [("PROSE", PROSE), ("CODE", CODE), ("THINK", THINK)]:
    r0_hits = np.zeros(6, dtype=int) # rank 0..4, 5=miss
    d2_hits = np.zeros(5, dtype=int) # rank 0..3, 4=miss (given a1 hit)
    br1_hit = 0; br1_tot = 0
    for n in grp:
        t = traces[n]; ids = t['ids']; a = t['a']
        for i in range(len(a)):
            pos = int(a[i])
            if pos + 5 >= len(ids): continue
            g1 = int(ids[pos + 1])
            top5 = t['r0_id'][i]
            found = 5
            for r in range(5):
                if int(top5[r]) == g1:
                    found = r; break
            r0_hits[found] += 1
            if found == 0:
                g2 = int(ids[pos + 2])
                l2 = t['lin_id'][i, 1]
                f2 = 4
                for r in range(4):
                    if int(l2[r]) == g2: f2 = r; break
                d2_hits[f2] += 1
            elif found in (1, 2, 3):
                br1_tot += 1
                g2 = int(ids[pos + 2])
                if int(t['br_d1_id'][i, found - 1, 0]) == g2:
                    br1_hit += 1
    tot = r0_hits.sum()
    print(f"{label:5s} Depth-1 rank hits (n={tot}): " +
          " ".join(f"r{r}={100*r0_hits[r]/tot:.1f}%" for r in range(5)) +
          f" miss={100*r0_hits[5]/tot:.1f}% (top5={100*(tot-r0_hits[5])/tot:.1f}%)")
    t2 = d2_hits.sum()
    print(f"      Depth-2|a1  (n={t2}): " +
          " ".join(f"r{r}={100*d2_hits[r]/t2:.1f}%" for r in range(4)) +
          f" miss={100*d2_hits[4]/t2:.1f}% | br(b1/c1/d1)->d2 hit={100*br1_hit/max(1,br1_tot):.1f}% ({br1_hit}/{br1_tot})")

# 2. Fit leave-one-prompt-out cross-validated runner-up probability model + top-1 fused model
# For top-1: p1 = sig(b0 + w0*logit(conf) + w1*margin)  (using our already-proven 3-param model!)
# For runner-up rank k (k=1..4) with logit gap gap = s_0 - s_k >= 0 and s_k - s_{k+1}:
#   fit logistic: p_rk = sig(c0 + c1*logit(1-p1) + c2*gap + c3*(rank==1))
def fit_logreg(X, y, l2=1e-2, iters=60):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sig(X @ w)
        g = X.T @ (p - y) + l2 * w
        H = (X.T * (p * (1.0 - p))) @ X + l2 * np.eye(X.shape[1])
        w -= np.linalg.solve(H, g)
    return w

# Collect top-1 data and runner-up data per prompt
top1_data = {}
run_data = {}
for n in names:
    t = traces[n]; ids = t['ids']; a = t['a']
    X1, y1, Xr, yr = [], [], [], []
    for i in range(len(a)):
        pos = int(a[i])
        if pos + 5 >= len(ids): continue
        # Linear slots 0..4
        for j in range(5):
            if j > 0 and int(t['lin_id'][i, j-1, 0]) != int(ids[pos + j]):
                break # conditional on prefix match
            cf = float(t['lin_conf'][i, j])
            mrg = float(t['lin_val'][i, j, 0] - t['lin_val'][i, j, 1])
            hit = 1.0 if int(t['lin_id'][i, j, 0]) == int(ids[pos + 1 + j]) else 0.0
            X1.append([1.0, logit(cf), max(0.0, mrg)])
            y1.append(hit)
            # Runner-up candidates at slot j=0 (ranks 1..4) and j=1 (rank 1)
            if j == 0:
                s0 = float(t['r0_val'][i, 0])
                for r in range(1, 5):
                    gap = max(0.0, s0 - float(t['r0_val'][i, r]))
                    rhit = 1.0 if int(t['r0_id'][i, r]) == int(ids[pos + 1]) else 0.0
                    Xr.append([1.0, logit(cf), gap, float(r == 1), float(r == 2)])
                    yr.append(rhit)
            elif j == 1:
                s0 = float(t['lin_val'][i, 1, 0])
                for r in range(1, 3):
                    gap = max(0.0, s0 - float(t['lin_val'][i, 1, r]))
                    rhit = 1.0 if int(t['lin_id'][i, 1, r]) == int(ids[pos + 2]) else 0.0
                    Xr.append([1.0, logit(cf), gap, float(r == 1), float(r == 2)])
                    yr.append(rhit)
    top1_data[n] = (np.array(X1), np.array(y1))
    run_data[n]  = (np.array(Xr), np.array(yr))

# Fit LOPO weights
w1_lopo, wr_lopo = {}, {}
for hold in names:
    X1 = np.vstack([top1_data[n][0] for n in names if n != hold])
    y1 = np.concatenate([top1_data[n][1] for n in names if n != hold])
    Xr = np.vstack([run_data[n][0] for n in names if n != hold])
    yr = np.concatenate([run_data[n][1] for n in names if n != hold])
    w1_lopo[hold] = fit_logreg(X1, y1)
    wr_lopo[hold] = fit_logreg(Xr, yr)

w1_all = fit_logreg(np.vstack([top1_data[n][0] for n in names]), np.concatenate([top1_data[n][1] for n in names]))
wr_all = fit_logreg(np.vstack([run_data[n][0] for n in names]), np.concatenate([run_data[n][1] for n in names]))
print(f"\nPooled top-1 weights (b, logit_conf, margin): {np.round(w1_all, 4)}")
print(f"Pooled runner-up weights (b, logit_conf, gap, is_r1, is_r2): {np.round(wr_all, 4)}")

# Also check recycled top-1 calibration per lag e=1..3
rec_w1_lopo = {}
for lag in (1, 2, 3):
    rdata = {}
    for n in names:
        t = traces[n]; ids = t['ids']; a = t['a']; rt = rec[n][lag]
        X, y = [], []
        for i in range(len(a)):
            pos = int(a[i])
            if pos + 5 >= len(ids): continue
            # rec[n][lag] has shape (155, 5-lag) or similar - inspect on first call
            if lag == 1 and n == names[0] and i == 0:
                print("rec[lag=1] keys:", sorted(rt.keys()), {k: v.shape for k,v in rt.items() if hasattr(v,'shape')})
            break
    break
