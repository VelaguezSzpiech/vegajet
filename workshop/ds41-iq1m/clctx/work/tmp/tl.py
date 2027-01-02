import sys,collections
sys.argv=['x',sys.argv[1],sys.argv[2],*sys.argv[3:]]
f,want,arm,mode=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
steps={};order=[];cur=None
for l in open(f):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M':
        cur=(int(t[1]),int(t[2])); steps.setdefault(cur,dict(P=[],C={}))
        if cur not in order: order.append(cur)
    elif t[0]=='C': steps[cur]['C'][int(t[2])]=tuple(map(int,t[3:7]))
    else: steps[cur]['P'].append(t)
acc=collections.defaultdict(lambda:[0,0.0]); shown=False; spans=collections.defaultdict(list)
for c in order:
    if c[1]!=want or c[0]//1000!=arm: continue
    S=steps[c]; ev=[]; h0=None
    for t in S['P']:
        r=int(t[2]); g0,ho0,g1,ho1=S['C'][r]; off=((ho0/1e3-g0/25)+(ho1/1e3-g1/25))/2
        s,e=int(t[10]),int(t[11])
        if e==0: continue
        ev.append((s/25+off,e/25+off,r,t[4].replace('@vram','').replace('vj_ds41_iq1m_',''),int(t[5]),int(t[9])/1e3))
    ev.sort(); 
    # index blocks: from first scan to last emit, clusters of index kernels on r0
    idx=[x for x in ev if x[3] in('wave_score','wave_score_mx4_m6','hist','digit','count','emit','gather','idx_select_m6')]
    cl=[]
    for x in idx:
        if cl and x[0]-cl[-1][-1][1]<700: cl[-1].append(x)
        else: cl.append([x])
    for i,k in enumerate(cl):
        spans[i].append((k[-1][1] if 1 else 0)-k[0][0]); 
        if len(cl)>i:
            d=collections.Counter()
            for x in k:
                if x[2]==0: d[x[3]]+=x[1]-x[0]
            acc[i][0]+=1; acc[i][1]=dict((a,round(b)) for a,b in d.items())
    if mode=='show' and not shown:
        shown=True
        k=cl[int(sys.argv[5])]; a,b=k[0][0]-150,k[-1][1]+80; n=0
        for x in ev:
            if a<=x[0]<=b and n<int(sys.argv[6]): n+=1; print(f'{x[0]-a:8.1f} {x[1]-a:8.1f} {x[1]-x[0]:7.1f} r{x[2]} {x[3]} {x[4]} enq {x[5]-a:8.1f}')
for i in sorted(spans): v=sorted(spans[i]); print(i,'span median',round(v[len(v)//2]),'n',len(v),acc[i][1])
