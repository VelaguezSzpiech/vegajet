# idle_layer.py TRACE...: time in which no card runs a launch (waiting launches do not count), per layer group and by the launches around the gap
import sys,collections,statistics as st
sys.argv,files=sys.argv[:1],sys.argv[1:]
IDX={'wave_score','wave_score_mx4_m6','hist','digit','count','emit','gather','idx_select_m6'}
def load(f):
    S={};order=[]
    for l in open(f):
        t=l.rstrip('\n').split('\t')
        if t[0]=='M':
            cur=(int(t[1]),int(t[2]))
            if cur not in S: S[cur]=([],{}); order.append(cur)
        elif t[0]=='C': S[cur][1][int(t[2])]=tuple(map(int,t[3:7]))
        else: S[cur][0].append(t)
    for c in order:
        ev=[]
        for t in S[c][0]:
            g0,h0,g1,h1=S[c][1][int(t[2])];off=((h0/1e3-g0/25)+(h1/1e3-g1/25))/2
            if int(t[11]): ev.append((int(t[10])/25+off,int(t[11])/25+off,int(t[2]),t[4].replace('@vram','').replace('vj_ds41_iq1m_','')))
        yield c,sorted(ev)
for f in files:
    G=collections.defaultdict(list)
    for c,ev in load(f):
        w=[e for e in ev if 'p2p_wait' not in e[3]]; cl=[]
        for e in w:
            if e[3] in IDX and e[2]==0:
                if cl and e[0]-cl[-1][1]<700: cl[-1][1]=e[1]
                else: cl.append([e[0],e[1]])
        end=w[0][0];tot=0;part=collections.Counter()
        for e in w:
            g=e[0]-end
            if g>0:
                tot+=g; k='elsewhere'
                for i,(a,b) in enumerate(cl):
                    n='low' if i<3 else 'l20' if i==3 else 'cons'
                    if a-600<=end<a+1: k=n+' before'
                    elif a<end<b-1: k=n+' inside'
                    elif b-1<=end<b+260: k=n+' after'
                    if k!='elsewhere': break
                part[k]+=g
            end=max(end,e[1])
        G[c[1],c[0]//1000].append((tot,end-w[0][0],len(cl),part))
    for k,v in sorted(G.items()):
        keys=sorted({x for r in v for x in r[3]})
        print(f'{f} rows={k[0]} arm={k[1]} n={len(v)} index layers seen={v[0][2]} step={st.median(r[1] for r in v):.0f} idle={st.median(r[0] for r in v):.0f} | '+', '.join(f'{x} {st.median(r[3][x] for r in v):.0f}' for x in keys))
