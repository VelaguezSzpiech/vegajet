#!/usr/bin/env python3
"""CPU study of the index screen: bound width vs score spread, tighter-bound counterfactuals,
and repeated-text tie effect. Uses seed-long1200.bin and golden pos16 q/w (long case). ESTIMATE only."""
import struct, sys, numpy as np
seed_path, gold_path = sys.argv[1], sys.argv[2]
raw = open(seed_path, 'rb').read(); assert raw[:8] == b'H41SEED1'
layers, tiles_seed, ring = struct.unpack_from('<3I', raw, 8)
SPARSE = (0,1,5,9,13,17,21,25,29,33,37,41)
o = 24; data = {}
for l in range(layers):
    if l in SPARSE:
        o += tiles_seed*576*4*2
        keys = np.frombuffer(raw, np.float32, tiles_seed*128, o).reshape(tiles_seed,128); o += tiles_seed*128*4
        scr = np.frombuffer(raw, np.uint32, tiles_seed*36, o).reshape(tiles_seed,36); o += tiles_seed*144
        data[l] = (keys, scr)
    else: o += ring*576*2
g = np.load(gold_path); MP = 190464//4
def scan_share(own, card):
    m = min(own, MP); a=m*card//3; b=m*(card+1)//3
    s=(own-MP+2-card)//3 if own>MP else 0
    return a,b-a,MP,b-a+s
def patw(a,n0,n1,n):
    w=np.zeros(tiles_seed,int)
    for lo,hi in ((a,a+n0),(n1,n1+(n-n0))):
        if hi<=lo: continue
        q,rem=divmod(hi-lo,tiles_seed); w+=q; st=lo%tiles_seed
        for k in range(rem): w[(st+k)%tiles_seed]+=1
    return w
def layer_scores(l):
    keys, scr = data[l]
    k8 = scr[:,:32].copy().view(np.int8).reshape(tiles_seed,128).astype(np.float64)
    scale = scr[:,32].copy().view(np.float32).astype(np.float64)
    err = scr[:,33].copy().view(np.float32).astype(np.float64)
    nk = scr[:,34].copy().view(np.float32).astype(np.float64)
    q=g[f'L{l}_indexer_q'].astype(np.float64); wt=g[f'L{l}_indexer_weights'].astype(np.float64)
    q8=np.empty_like(q); qs=np.empty(16); A=B=0.0
    for h in range(16):
        top=np.max(np.abs(q[h])); sc=top/127.0 if top>0 else 1.0; r=np.rint(q[h]/sc); d=q[h]-r*sc
        q8[h]=r; qs[h]=sc; A+=abs(wt[h])*np.sqrt(np.sum(q[h]**2)); B+=abs(wt[h])*np.sqrt(np.sum(d**2))
    A*=1.00001; B*=1.00001
    dots=np.maximum(0.0, k8 @ q8.T)
    s=(dots @ (wt*qs))*scale
    Ek=err*A; Eq=nk*B + 1e-5*A*nk
    return s, Ek, Eq
def frac_pass(s, E, pos, alpha=1.0, jitter=0.0, seed=0):
    rng=np.random.default_rng(seed); nrows=len(s)
    sj = s + (rng.normal(0, jitter, nrows) if jitter else 0.0)
    lo=sj-alpha*E; up=sj+alpha*E
    per=1024.0/(Acur*16.0)
    lb=np.clip(np.floor(lo*per),0,1023).astype(int); ub=np.clip(np.floor(up*per),0,1023).astype(int)
    own=pos//4; tot=0; pas=0
    for card in range(3):
        a,n0,n1,n=scan_share(own,card); w=patw(a,n0,n1,n)
        if (w==0).all(): continue
        hist=np.bincount(lb,weights=w,minlength=1024).astype(np.float64)
        # continuous tie-break: distribute integer counts proportionally? keep exact kernel cut for jitter=0
        cum=0; cut=0
        for b in range(1023,-1,-1):
            cum+=hist[b]
            if cum>=511: cut=b; break
        tot+=n; pas+=w[ub>=cut].sum()
    return 100.0*pas/tot
for pos in (200000,1000000):
    print(f'== pos {pos}')
    print('layer  std(s)  range5-95   2E    2E/std   Ek%  Eq%   pass%  a0.5   a0.25  a0     detied%')
    sums={k:[] for k in ('pass','a05','a025','a0','det')}
    for l in SPARSE:
        s,Ek,Eq = layer_scores(l)
        Acur = 16.0  # placeholder not used by caller below
        # compute A again for per
        keys,scr=data[l]; q=g[f'L{l}_indexer_q'].astype(np.float64); wt=g[f'L{l}_indexer_weights'].astype(np.float64)
        A=0.0
        for h in range(16):
            top=np.max(np.abs(q[h])); sc=top/127.0 if top>0 else 1.0; r=np.rint(q[h]/sc); d=q[h]-r*sc
            A+=abs(wt[h])*np.sqrt(np.sum(q[h]**2))
        Acur=A*1.00001
        E=Ek+Eq
        # define frac manually using Acur
        def fp(alpha=1.0,jitter=0.0,seed=0):
            rng=np.random.default_rng(seed); sj=s+(rng.normal(0,jitter,len(s)) if jitter else 0.0)
            lo=sj-alpha*E; up=sj+alpha*E
            per=1024.0/(Acur*16.0)
            lb=np.clip(np.floor(lo*per),0,1023).astype(int); ub=np.clip(np.floor(up*per),0,1023).astype(int)
            own=pos//4; tot=pas=0
            for card in range(3):
                a,n0,n1,n=scan_share(own,card); w=patw(a,n0,n1,n)
                hist=np.bincount(lb,weights=w,minlength=1024).astype(np.float64)
                cum=0; cut=0
                for b in range(1023,-1,-1):
                    cum+=hist[b]
                    if cum>=511: cut=b; break
                tot+=n; pas+=w[ub>=cut].sum()
            return 100.0*pas/tot
        p1=fp(1.0); p05=fp(0.5); p025=fp(0.25); p0=fp(0.0)
        det=np.mean([fp(1.0,0.02*np.std(s),seed) for seed in range(5)])
        std=np.std(s); rng95=np.percentile(s,95)-np.percentile(s,5); m2E=2*np.mean(E)
        print(f'L{l:<2}  {std:8.4g} {rng95:9.4g} {m2E:8.4g} {m2E/(std+1e-30):7.2f}  {100*np.mean(Ek)/np.mean(E):4.0f} {100*np.mean(Eq)/np.mean(E):4.0f}  {p1:6.1f} {p05:6.1f} {p025:6.1f} {p0:5.1f}   {det:6.1f}')
        for k,v in (('pass',p1),('a05',p05),('a025',p025),('a0',p0),('det',det)): sums[k].append(v)
    print('  mean:', {k:round(float(np.mean(v)),2) for k,v in sums.items()})
