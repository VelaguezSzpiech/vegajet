import sys,collections
def load(f,arm):
    steps={};order=[];cur=None
    for l in open(f):
        t=l.rstrip('\n').split('\t')
        if t[0]=='M':
            cur=(int(t[1]),int(t[2]));
            if cur not in steps: steps[cur]=dict(P=[],C={},M=[]); order.append(cur)
            steps[cur]['M'].append((t[3],int(t[4])/1e3))
        elif t[0]=='C': steps[cur]['C'][int(t[2])]=tuple(map(int,t[3:7]))
        else: steps[cur]['P'].append(t)
    for c in order:
        if c[1]!=1 or c[0]//1000!=arm: continue
        S=steps[c];ev=[]
        for t in S['P']:
            r=int(t[2]);g0,h0,g1,h1=S['C'][r];off=((h0/1e3-g0/25)+(h1/1e3-g1/25))/2
            s,e=int(t[10]),int(t[11])
            if e: ev.append((s/25+off,e/25+off,r,t[4].replace('@vram','').replace('vj_ds41_iq1m_',''),int(t[5])))
        ev.sort();yield c,S['M'],ev
IDX={'wave_score','wave_score_mx4_m6','hist','digit','count','emit','gather','idx_select_m6','wave_score_mx4_q4_m6'}
for f in sys.argv[1:]:
  for arm in (0,1):
    R=[]
    for c,M,ev in load(f,arm):
        t0,t1=ev[0][0],max(e[1] for e in ev); work=[e for e in ev if 'p2p_wait' not in e[3]]
        gaps=[];end=t0;last=None
        for e in work:
            if e[0]>end: gaps.append((e[0]-end,last,e[3],end))
            if e[1]>end: end=e[1];last=e[3]
        big=[g for g in gaps if g[0]>25]
        ix=sum(e[1]-e[0] for e in work if e[3] in IDX and e[2]==0)
        d=collections.Counter()
        for g in big: d[(g[1],g[2])]+=g[0]
        R.append((t1-t0,sum(g[0] for g in gaps),sum(g[0] for g in big),len(big),ix,len(ev),d))
    if not R: continue
    R.sort(key=lambda x:x[0]);m=R[len(R)//2]
    print(f'{f} arm {arm} n={len(R)} span={m[0]:.0f} no card works={m[1]:.0f} of it gaps>25us={m[2]:.0f} ({m[3]}) index kernels={m[4]:.0f} packets={m[5]}')
    for k,v in m[6].most_common(9): print(f'     {v:7.0f} {k}')
