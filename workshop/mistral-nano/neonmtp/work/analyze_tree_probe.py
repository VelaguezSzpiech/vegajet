#!/usr/bin/env python3
"""Analyze VJ_M5N_TREE traces: exact linear K=1..8 and dynamic EAGLE-2 tree E[tok] for M=2..24."""
import json, sys, heapq, collections

path = sys.argv[1]
trees = []
results = []
for line in open(path):
    if line.startswith("VJ_M5N_TREE "):
        trees.append(json.loads(line[len("VJ_M5N_TREE "):]))
    elif line.startswith("VJ_M5N_RESULT "):
        results.append(json.loads(line[len("VJ_M5N_RESULT "):]))

if results:
    print("=== RESULT SUMMARY ===")
    for r in results:
        pid = r["id"]
        nt = len(r["ids"]) - 1
        pm = r["prefill_ms"]
        dm = r["decode_ms"]
        pt = r["prompt_tokens"]
        if pid.startswith("C") and "_prof" not in pid:
            c = int(pid[1:])
            nchunks = (pt + c - 1) // c
            print(f"  {pid:12s} prompt={pt:3d} chunks={nchunks:3d} prefill={pm:7.2f}ms -> {pm/nchunks:6.2f} ms/step ({pm/pt:5.2f} ms/tok)")
        else:
            st = max(1, r.get("steps", 0))
            tr = r.get("tried", [0,0,0])
            hi = r.get("hit", [0,0,0])
            pstr = "/".join(f"{hi[i]/tr[i]:.2f}" if tr[i] else "-" for i in range(3))
            print(f"  {pid:22s} spec={r.get('spec','-'):3s} sh={r.get('mtp_shift',0)} tok={nt:3d} {nt/(dm*1e-3) if dm>0 else 0:6.1f} t/s "
                  f"tok/st={nt/st:.2f} p=[{pstr}] dr={r.get('draft_ms',0)/st:.2f} ver={r.get('verify_ms',0)/st:.2f}")

by_group = collections.defaultdict(list)
for t in trees:
    pid = t["id"]
    sh = t.get("shift", 0)
    cat = "code" if "rust" in pid or "code" in pid else "prose"
    by_group[f"{cat}_sh{sh}"].append(t)
    by_group[f"{pid}"].append(t)

def eval_linear(tlist, K):
    emitted = 0
    for t in tlist:
        # Build children map: parent -> list of (rank, cid, is_truth)
        ch = collections.defaultdict(list)
        for cid, par, dep, tok, pe5, rk, is_t in t["edges"]:
            ch[par].append((rk, cid, is_t))
        cur = 0
        acc = 0
        for d in range(K):
            cands = sorted(ch.get(cur, []))
            if not cands: break
            rk, cid, is_t = cands[0]  # greedy top-1
            if is_t:
                acc += 1
                cur = cid
            else:
                break
        emitted += 1 + acc
    return emitted / max(1, len(tlist))

def eval_tree(tlist, M_budget, max_depth=8, tau=0.0):
    emitted = 0
    used_m = 0
    max_d_used = 0
    for t in tlist:
        ch = collections.defaultdict(list)
        for cid, par, dep, tok, pe5, rk, is_t in t["edges"]:
            ch[par].append((cid, dep, pe5 * 1e-5, rk, is_t))
        # Priority queue of frontier edges: (-cum_p, rank, cid, dep, is_t)
        pq = []
        for cid, dep, p, rk, is_t in ch.get(0, []):
            if dep <= max_depth:
                heapq.heappush(pq, (-p, rk, cid, dep, is_t))
        m = 1
        best_true_depth = 0
        max_dep_step = 0
        while m < M_budget and pq:
            neg_cp, rk, cid, dep, is_t = heapq.heappop(pq)
            cp = -neg_cp
            if cp < tau:
                break
            m += 1
            if dep > max_dep_step: max_dep_step = dep
            if is_t and dep > best_true_depth:
                best_true_depth = dep
            if dep < max_depth:
                for ncid, ndep, np, nrk, nis_t in ch.get(cid, []):
                    heapq.heappush(pq, (-(cp * np), nrk, ncid, ndep, nis_t))
        emitted += 1 + best_true_depth
        used_m += m
        max_d_used += max_dep_step
    n = max(1, len(tlist))
    return emitted / n, used_m / n, max_d_used / n

def eval_recall(tlist):
    # Top-k recall along true path at depths 1..8
    print("  Oracle top-k recall along true path (conditional on parent on true path):")
    for d in range(1, 9):
        n_par = 0
        hits = {1:0, 2:0, 3:0, 4:0, 6:0, 8:0}
        for t in tlist:
            # Find true node at depth d-1
            true_par = 0
            ok = True
            for prev_d in range(1, d):
                found = None
                for cid, par, dep, tok, pe5, rk, is_t in t["edges"]:
                    if par == true_par and dep == prev_d and is_t:
                        found = cid
                        break
                if found is None:
                    ok = False
                    break
                true_par = found
            if not ok:
                continue
            # Check children of true_par
            kids = [e for e in t["edges"] if e[1] == true_par and e[2] == d]
            if not kids:
                continue
            n_par += 1
            for cid, par, dep, tok, pe5, rk, is_t in kids:
                if is_t:
                    for k in hits:
                        if rk < k: hits[k] += 1
        if n_par == 0: continue
        s = " ".join(f"top{k}:{100*hits[k]/n_par:4.1f}%" for k in [1,2,3,4,6,8])
        print(f"    depth {d} (n={n_par:3d}): {s}")

for name in sorted(by_group.keys()):
    if not (name.startswith("prose_sh") or name.startswith("code_sh")):
        continue
    tlist = by_group[name]
    print(f"\n================ GROUP: {name} (n={len(tlist)} positions) ================")
    eval_recall(tlist)
    lin = "  ".join(f"K={k}:{eval_linear(tlist, k):.3f}" for k in [1,2,3,4,5,6,8])
    print(f"  Linear E[tok]: {lin}")
    print("  Dynamic EAGLE-2 Priority-Queue Tree E[tok] (M_budget, max_depth=8):")
    for M in [2, 3, 4, 6, 8, 10, 12, 16, 20, 24]:
        e8, m8, d8 = eval_tree(tlist, M, max_depth=8, tau=0.0)
        e4, m4, d4 = eval_tree(tlist, M, max_depth=4, tau=0.0)
        e6, m6, d6 = eval_tree(tlist, M, max_depth=6, tau=0.0)
        print(f"    M={M:2d}: D<=4 -> {e4:.3f} (avgM={m4:4.1f}) | D<=6 -> {e6:.3f} (avgM={m6:4.1f}) | D<=8 -> {e8:.3f} (avgM={m8:4.1f}, avgMaxD={d8:.2f})")
    print("  Adaptive threshold tau sweep (M_budget=16, max_depth=8):")
    for tau in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
        et, mt, dt = eval_tree(tlist, 16, max_depth=8, tau=tau)
        print(f"    tau={tau:4.2f}: E[tok]={et:.3f}, avgM={mt:5.2f}, avgMaxD={dt:.2f}")
    # Depth-1 true softmax prob calibration
    print("  Depth-1 TRUE softmax prob calibration:")
    bins = [(0.0,0.2),(0.2,0.4),(0.4,0.6),(0.6,0.8),(0.8,0.9),(0.9,0.97),(0.97,1.01)]
    bc = [[0,0] for _ in bins]
    for t in tlist:
        for cid, par, dep, tok, pe5, rk, is_t in t["edges"]:
            if par == 0 and dep == 1 and rk == 0:
                p = pe5 * 1e-5
                for i,(lo,hi) in enumerate(bins):
                    if lo <= p < hi:
                        bc[i][0] += is_t; bc[i][1] += 1; break
    print("    " + " ".join(f"[{lo:.2f},{hi:.2f}):{h}/{n}({100*h/max(1,n):.0f}%)" for (lo,hi),(h,n) in zip(bins,bc)))
