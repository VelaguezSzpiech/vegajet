#!/usr/bin/env python3
"""after_writer.py TRACE: time of the same launch (kernel, grid, sizes, card) by the launch directly in front of it. Does a launch start slower after writes to other cards?"""
import collections,struct,statistics as s,sys
P=collections.defaultdict(list)
for l in open(sys.argv[1]):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M': cur=(t[1],t[2])
    elif t[0]=='P' and cur[1]=='1' and int(t[10]): 
        a=bytes.fromhex(t[-1]); w=[x for x in struct.unpack_from(f'<{len(a)//4}I',a)]
        n=t[4].split('@')[0].replace('vj_ds41_iq1m_',''); sz=tuple(w[6:9]) if n=='dense_q5k_row1_f32' else ()
        P[t[2],cur[0]].append((int(t[10]),int(t[11]),n,t[5],sz))
g=collections.defaultdict(list)
for (r,_),v in P.items():
    v.sort()
    for a,b in zip(v,v[1:]):
        if b[2].startswith(('dense','mixpair','bf16','gu_','csa','down','post_y')): g[(b[2],b[3],b[4])+(r,a[2]+('' if b[0]-a[1]<25 else ' (pause)'))].append((b[1]-b[0])*.04)
for k,v in sorted(g.items(),key=str):
    if len(v)>=24: print(f'{k[0]:22s} {str(k[2]):20s} card {k[3]} after {k[4]:32s} n {len(v):4d} median {s.median(v):6.2f}  p25 {s.quantiles(v)[0]:6.2f} p75 {s.quantiles(v)[2]:6.2f}')
