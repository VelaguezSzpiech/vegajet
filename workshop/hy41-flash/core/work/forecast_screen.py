#!/usr/bin/env python3
"""CPU forecast from a seeded cache: share of candidate pools (tiles) that the int8 screen lets through
to FP32 rescoring for the real golden indexer query and weights at pos 16 (long case), per sparse layer,
for positions 200000 and 1000000 and each card's scan share. Repeated seed tiles are a stand-in."""
import struct, sys, numpy as np
seed_path, gold_path = sys.argv[1], sys.argv[2]
raw = open(seed_path, 'rb').read()
assert raw[:8] == b'H41SEED1'
layers, tiles_seed, ring = struct.unpack_from('<3I', raw, 8)
SPARSE = (0,1,5,9,13,17,21,25,29,33,37,41)
o = 24; data = {}
for l in range(layers):
    if l in SPARSE:
        ncache=tiles_seed*576*4*2; nkeys=tiles_seed*128*4; nscr=tiles_seed*144
        o += ncache
        keys = np.frombuffer(raw, np.float32, tiles_seed*128, o).reshape(tiles_seed,128); o += nkeys
        scr = np.frombuffer(raw, np.uint32, tiles_seed*36, o).reshape(tiles_seed,36); o += nscr
        data[l] = (keys, scr)
    else:
        o += ring*576*2
g = np.load(gold_path)
MIRRORED_POOLS = 190464 // 4
def scan_share(own, card):
    m = min(own, MIRRORED_POOLS)
    a = m*card//3; b = m*(card+1)//3
    s = (own - MIRRORED_POOLS + 2 - card)//3 if own > MIRRORED_POOLS else 0
    return a, b-a, MIRRORED_POOLS, b-a+s
def pattern_weights(a, n0, n1, n):
    w = np.zeros(tiles_seed, int)
    for lo, hi in ((a, a+n0), (n1, n1+(n-n0))):
        if hi <= lo: continue
        # counts of r=t%tiles_seed for t in [lo,hi)
        q, rem = divmod(hi-lo, tiles_seed)
        w += q
        start = lo % tiles_seed
        for k in range(rem): w[(start+k) % tiles_seed] += 1
    assert w.sum() == n
    return w
def screen_layer(l, pos):
    keys, scr = data[l]
    k8 = scr[:, :32].copy().view(np.int8).reshape(tiles_seed,128).astype(np.float32)
    scale = scr[:,32].copy().view(np.float32)
    err = scr[:,33].copy().view(np.float32)
    nk = scr[:,34].copy().view(np.float32)
    q = g[f'L{l}_indexer_q'].astype(np.float64)
    wt = g[f'L{l}_indexer_weights'].astype(np.float64)
    q8 = np.empty_like(q); qs = np.empty(16); A = 0.0; B = 0.0
    for h in range(16):
        top = np.max(np.abs(q[h])); sc = top/127.0 if top>0 else 1.0
        r = np.rint(q[h]/sc); d = q[h]-r*sc
        q8[h] = r; qs[h] = sc
        A += abs(wt[h])*np.sqrt(np.sum(q[h]*q[h])); B += abs(wt[h])*np.sqrt(np.sum(d*d))
    A *= 1.00001; B *= 1.00001
    dots = np.maximum(0.0, k8.astype(np.float64) @ q8.T)
    s = (dots @ (wt*qs)) * scale.astype(np.float64)
    E = err.astype(np.float64)*A + nk.astype(np.float64)*B + 1e-5*A*nk.astype(np.float64)
    lo = s-E; up = s+E
    per = 1024.0/(A*16.0)
    lb = np.clip(np.floor(lo*per),0,1023).astype(int)
    ub = np.clip(np.floor(up*per),0,1023).astype(int)
    own = pos // 4
    out = []
    for card in range(3):
        a,n0,n1,n = scan_share(own, card)
        w = pattern_weights(a,n0,n1,n)
        hist = np.bincount(lb, weights=w, minlength=1024)
        cum = 0; cut = 0
        for b in range(1023,-1,-1):
            cum += hist[b]
            if cum >= 511: cut = b; break
        passed = int(w[ub >= cut].sum())
        out.append((n, passed, cut))
    return out
for pos in (200000, 1000000):
    print(f'== pos {pos} (own pool {pos//4}; 16 indexer heads per pool; candidates per card)')
    totn = totp = 0; worst = 0; best = 100
    for l in SPARSE:
        res = screen_layer(l, pos)
        ns = [n for n,_,_ in res]; ps = [p for _,p,_ in res]
        rate = 100.0*sum(ps)/sum(ns)
        worst = max(worst, rate); best = min(best, rate)
        totn += sum(ns); totp += sum(ps)
        print(f'  L{l}: candidates {ns} pass {ps} = {rate:.2f}%  (cuts {[c for _,_,c in res]})')
    print(f'  mean over 12 sparse layers: {100.0*totp/totn:.2f}% pools rescored (range {best:.2f}-{worst:.2f}%); attention has 32 heads over ~1/3 of selected pools per card')
