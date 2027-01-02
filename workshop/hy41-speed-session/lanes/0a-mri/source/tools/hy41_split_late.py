#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_split_late.py DIR/split.log   Floor of the collecting, true latency of cells that were really awaited, duration of one exchanged tile (unstamped steps)."""
import sys
import numpy as np
W,L,SENT,NORM=64,42,14,32; rec=16+L*W*8
raw=np.fromfile(sys.argv[1],np.uint8).reshape(-1,rec)
h=raw[:,:16].copy().view('<u4'); t=raw[:,16:].copy().view('<u8').reshape(-1,L,W).astype(np.int64)/25.
S={}
for a,b in zip(h,t): S.setdefault(int(a[1]),{})[int(a[2])]=b
SP={0,1,5,9,13,17,21,25,29,33,37,41}; T=lambda l,c:((7,6,14) if l in SP else (4,10,11))[c]
pos=[p for p in S if not any(10<=p<50 or 1000<=p<1040 for _ in [0])]
floorfirst=[];floorall=[];lat={};spread={};dur={};start={}
for p in pos:
    A=S[p]
    seen=np.full((3,3,L,14),np.nan); sent=np.full((3,L,14),np.nan)
    for c in range(3):
        for l in range(L):
            sent[c,l,:T(l,c)]=A[c][l,SENT:SENT+T(l,c)]; at=NORM+2
            for q in range(3):
                if q!=c: seen[c,q,l,:T(l,q)]=A[c][l,at:at+T(l,q)]; at+=T(l,q)
            b=A[c][l,:T(l,c)]; dur.setdefault((l in SP,c),[]).append(np.median(sent[c,l,:T(l,c)]-b)); start.setdefault((l in SP,c),[]).append(b.max()-b.min())
            spread.setdefault((l in SP,c),[]).append(np.nanmax(sent[c,l])-np.nanmin(sent[c,l]))
    beg=np.stack([A[c][:,NORM] for c in range(3)]); there=np.stack([A[c][:,NORM+1] for c in range(3)])
    d=np.array([[np.nanmin(seen[c,q]-sent[q]) if c!=q else 0 for q in range(3)] for c in range(3)])
    off=[0,(d[1,0]-d[0,1])/2,(d[2,0]-d[0,2])/2]
    for c in range(3):
        for l in range(L):
            last=max(np.nanmax(sent[q,l])+off[c]-off[q] for q in range(3) if q!=c)
            if last<beg[c,l]-3: floorall.append(there[c,l]-beg[c,l]); floorfirst.append(min(np.nanmin(seen[c,q,l]) for q in range(3) if q!=c)-beg[c,l])
            for q in range(3):
                if q==c: continue
                for i in range(T(l,q)):
                    s=seen[c,q,l,i]
                    if s>beg[c,l]+3.4: lat.setdefault((q,c),[]).append((s-(sent[q,l,i]+off[c]-off[q]), s-(np.nanmax(sent[q,l])+off[c]-off[q])))
pc=lambda v:' '.join('%.2f'%x for x in np.percentile(v,(1,10,50,90)))
print('floor when all peers were >3 us early: first tile seen',pc(floorfirst),'| all',pc(floorall),len(floorall))
for k in sorted(lat): v=np.array(lat[k]); print('sender->receiver',k,'cell sent->seen, only really awaited ones: per tile',pc(v[:,0]),'n',len(v))
for k in sorted(dur): print('sparse' if k[0] else 'window','card',k[1],'one own tile begin->sent',pc(dur[k]),'| begins spread',pc(start[k]),'| sends spread',pc(spread[k]))
