#!/usr/bin/env python3
"""sheet9.py [CASE]   Verify pass of today at 2, 3, 4 rows and the raw step, MEASURED with stamps (trace9): launch time = stamp to stamp less 1.6 us stamp less 0.88 us gap, mean of a part, slowest card a pass.
Beside it what sheet.py had (simulator, scaled) and the floor by bytes at 842 GB/s. Excess = measured - sheet.py; gap = measured - floor; in us a pass."""
import re,sys,collections,sheet
case=sys.argv[1] if len(sys.argv)>1 else 'code'
P=collections.defaultdict(lambda: collections.defaultdict(lambda:[0.,0.,0.,0]))
for l in open(sheet.C+'trace9.log',errors='replace'):
    m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+)(?: rows=(\d) entry=\d+ case=(\w+))?',l)
    if m and (not m[6] or m[7]==case):
        v=P[int(m[6] or 1)][m[2]]; v[int(m[3])]+=float(m[4])-2.48*int(m[5]); v[3]+=int(m[5]) if m[3]=='0' else 0
grp={'expert_gate/up':['expert gate/up'],'expert_down':['expert down'],'sites':['sites (relay)'],'out':['out, window','out, sparse'],'attend+gate':['attend+gate, window'],'ffn_first':['ffn_first (router, shared g/u, routed down)'],'ffn_out':['ffn_out'],
 'q_b+k_b+norm':['q_b+k_b+norm, window','q_b+k_b+norm, sparse'],'q_a+kv_a':['q_a+kv_a, window'],'ffn_in':['choice of the experts + list'],'attend+gate+index_store':['attend+gate+index, sparse'],'values':['values, window','values, sparse'],'q_a+kv_a+index_k':['q_a+kv_a+index_k, sparse'],'engram_kv':['engram product + site']}
out={}
for k in (2,3,4):
    T=sheet.rows(k); p=P[k]; p['sites']=[a+b for a,b in zip(p.pop('site_attn'),p.pop('site_ffn'))]; print(f'\n== {k} rows {case}: launch | n | MEASURED us a launch, cards 0 1 2 | sheet before | floor | EXCESS over the sheet a pass | GAP to the floor a pass'); ex=gp=0; tot=[0,0,0]; used=set()
    for n,v in sorted(p.items(),key=lambda x:-max(x[1][:3])):
        o=[T[g] for g in grp.get(n,[]) if g in T]; mx=max(v[:3]); tot=[t+x for t,x in zip(tot,v)]
        if o:
            s=max(sum(cnt*(us[c] if us[c] is not None else max(u or 0 for u in us)) for cnt,mb,us,_ in o) for c in range(3)); f=sum(c*mb for c,mb,*_ in o)*1e3/sheet.W; ex+=mx-s; gp+=mx-f
            print(f'{n:26s}{v[3]:4d}  {v[0]/v[3]:6.1f}{v[1]/v[3]:6.1f}{v[2]/v[3]:6.1f} | {s/v[3]:6.1f} | {f/v[3]:5.1f} | {mx-s:6.0f} | {mx-f:6.0f}')
        else: print(f'{n:26s}{v[3]:4d}  {v[0]/v[3]:6.1f}{v[1]/v[3]:6.1f}{v[2]/v[3]:6.1f}')
    N=sum(v[3] for v in p.values()); print(f'sum of {N} launches {[round(t) for t in tot]}, with gaps {max(tot)+N*.88:.0f}; pass without stamps in climb41 {sheet.ME[k]}; excess of the parts listed {ex:.0f}')
