import sys,collections,statistics as st
src=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read().split("if __name__")[0]
sys.argv=['d','/srv/dev/projects/ds41-iq1m/clmega/work/traces/mega15e-trace.tsv','1','3']; exec(src)
allq=lambda q,i:True
q5=lambda k:k.n.startswith(('dense_q5k','gu_q5','down_q5')) or 'q5k' in k.n
att=lambda k:q5(k) and k.part=='chain' and ('r64' in k.n or 'm6' in k.n or 'row1' in k.n) and 'gu' not in k.n
L=3.1
rt=lambda k:k.part=='routed' and k.n.startswith(('gu_','down_'))
q8=lambda k:'q8' in k.n or 'mixpair' in k.n
core=lambda k:k.n.startswith('csa')
small=lambda k:k.n.startswith(('post_y','state_prepare','prepare'))
b=lambda v,f:L+(v-L)*f if v>L else v
def mk(d=1,r=1,c=1,s=False,cut=0):
    def f(k,v):
        if q5(k) or q8(k): v=b(v,d)
        elif rt(k): v=b(v,r)
        elif core(k): v=b(v,c)
        elif s and small(k): v=min(v,4.5)
        return max(v-cut,.4) if cut and 'p2p_wait' not in k.n else v
    return f
S={'base':mk(),
 'dense x0.6 (p8 what-if everywhere)':mk(.6),
 'dense x0.45 (about 3 bit + int8)':mk(.45),
 'dense x0.45, routed x0.5':mk(.45,.5),
 'dense x0.45, routed x0.5, core x0.5, small 4.5':mk(.45,.5,.5,True),
 'dense x0.6, routed x0.5, core x0.5, small 4.5':mk(.6,.5,.5,True),
 'dense x0.3, routed x0.35, core x0.5, small 4.5':mk(.3,.35,.5,True),
 'dense x0.6 + 1.5 us less at every launch':mk(.6,cut=1.5),
 'dense x0.45, routed .5, core .5, small, 1.5 us less every launch':mk(.45,.5,.5,True,1.5)}
o=collections.defaultdict(list); n=collections.Counter(); t=collections.Counter()
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x)
    for a,f in S.items(): o[a].append(span(N,dep,{k:f(k,v) for k,v in pure.items()},Q,first,allq)[0]+ht)
    o['no queue order'].append(span(N,dep,pure,Q,first,lambda q,i:False)[0]+ht)
b=st.mean(o['base'])
for a,v in o.items(): print(f'{st.mean(v):7.0f} {st.mean(v)-b:+7.0f} {a}')
