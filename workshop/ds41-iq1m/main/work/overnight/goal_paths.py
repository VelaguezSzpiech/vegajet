import sys,collections,statistics as st
F,R,ARM=sys.argv[1],int(sys.argv[2]),sys.argv[3]
src=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read()
sys.argv=['d',F,str(R),ARM]; exec(src)
allq=lambda q,i:True
mat=lambda k:k.n.startswith(('dense_','gu_','down_','bf16','mixpair'))
wait=lambda k:'p2p_wait' in k.n
def eff(f): return lambda k,v:(3.1+max(v-3.1,0)*f if mat(k) else v)
def both(*fs):
    def g(k,v):
        for f in fs: v=f(k,v)
        return v
    return g
fuse=lambda k,v: v if wait(k) else max(v-2.6,.4)
att=lambda k,v: 3.1+(v-3.1)*.45 if k.n.startswith('csa') else v
small=lambda k,v: 3.1+(v-3.1)*.4 if k.n.startswith(('post_y','state_prepare','prepare','idx','wave')) else v
mix=lambda k,v: 3.1+(v-3.1)*.36 if k.n.startswith('mixpair') else v
S=[('launch overhead gone (-2.6 each)',fuse),('matrices 20% shorter',eff(.8)),('matrices 35% shorter',eff(.65)),('matrices 50% shorter',eff(.5)),('attention core x0.45',att),('prepare/post_y/index x0.4',small),('mix+q_a over 3 cards',mix),
('fuse+att+small+mix',both(fuse,att,small,mix)),('all, matrices -20%',both(eff(.8),fuse,att,small,mix)),('all, matrices -35%',both(eff(.65),fuse,att,small,mix)),('all, matrices -50%',both(eff(.5),fuse,att,small,mix))]
o=collections.defaultdict(list); H=[]
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x)
    H.append(ht); o['base'].append(span(N,dep,pure,Q,first,allq)[0]+ht); o['measured'].append(T)
    for n,f in S: o[n].append(span(N,dep,{k:f(k,v) for k,v in pure.items()},Q,first,allq)[0]+ht)
b=st.mean(o['base']); print('host after/before kernels',round(st.mean(H)))
for n,v in o.items(): print(f'{st.mean(v):8.0f} {st.mean(v)-b:+7.0f}  {n}')
