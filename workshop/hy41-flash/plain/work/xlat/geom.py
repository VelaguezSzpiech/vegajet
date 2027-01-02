"""geom.py  one kernel family (q8s_one), six geometries: measured stamps of trace5, 7, 8 against channel rules of the simulator. A rule that is true must explain the differences with ONE constant"""
import sys
sys.argv=['x','0','1']; exec(open('/srv/dev-bulk/builds/hy41/plain/xlat/spread.py').read().split("rng=np.random")[0])
import re,statistics as st
T=collections.defaultdict(list)
for n in(8,):
    for s in open(f'/srv/dev/projects/hy41-flash/draft2/work/cards/trace{n}.log',errors='replace'):
        if s.startswith('MRI layer='):
            d=dict(re.findall(r'(\w+)=(\S+)',s)); T[re.search(r'part=(.*?) card=',s).group(1),int(d['card']),int(d['layer'])].append(float(d['us']))
MM={c:[] for c in '012'};LL=[]
for s in open(P+'t8.dump'):
    p=s.split()
    if p[0]=='MEM': MM[p[1]].append((int(p[2]),int(p[3])))
    elif p[3].startswith('vj_hy41_q8s_one_l'): LL.append(p)
for c in MM: MM[c].sort()
G={}
for p in LL:
    c=p[1]; l=int(p[2]); a=struct.unpack_from('<Q',bytes.fromhex(p[8]))[0]; m=MM[c][bisect.bisect_right(MM[c],(a,1<<62))-1]
    part='engram_kv' if 24e6<m[1]<26e6 else 'out' if p[4]=='out' and l>1 else None
    if part: G.setdefault((p[3][8:],c,m[1],part),[]).append((l,p))
V=[('none',{'chan':1,'l2chan':1}),('4K mixed',{}),('4K plain',{'chan_hash':0}),('256B plain',{'chan_shift':2,'chan_hash':0}),('256B mixed',{'chan_shift':2}),('64K plain',{'chan_shift':10,'chan_hash':0})]
V+=[(n+' 520',dict(q,dram=520.)) for n,q in V[:3]]
R=[]
for (k,c,b,part),v in sorted(G.items()):
    ts=[t for l,_ in v for t in T.get((part,int(c),l),[])]
    if not ts: print('no stamp',k,c,b,part,[l for l,_ in v]); continue
    l,p=v[len(v)//2]; f,q=K.get(p[3]) or find(p[3]); ka=bytes.fromhex(p[8]); segs=[];used=set()
    for x in struct.unpack_from('<%dQ'%(len(ka)//8),ka):
        i=bisect.bisect_right(MM[c],(x,1<<62))-1
        if i<0 or x>=sum(MM[c][i]) or i in used: continue
        used.add(i); segs.append((MM[c][i][0],np.zeros(MM[c][i][1],np.uint8)))
    o=[card.launch(q,p[3],ka,(int(p[5])*int(p[7]),1,1),(int(p[7]),1,1),segs,threads=1,dry=False,par=par)['us'] for _,par in V]
    w=int(p[5])*int(p[7])//64; m=st.mean(ts); R.append((m,o,part))
    print(f'{k} card {c} {part} {b/1e6:.3f} MB, waves {b/w:.0f} B apart = {b/w/4096:.2f} x 4 KB: measured {m:.2f} sd {st.pstdev(ts):.2f} n {len(ts)} | '+' '.join(f'{n} {x:.2f}' for (n,_),x in zip(V,o)),flush=True)
for i,(n,_) in enumerate(V):
    d=[m-o[i] for m,o,_ in R]; print(f'{n:12} measured minus simulated: '+' '.join(f'{x:.2f}' for x in d)+f' | mean {st.mean(d):.2f} spread {st.pstdev(d):.2f}')
