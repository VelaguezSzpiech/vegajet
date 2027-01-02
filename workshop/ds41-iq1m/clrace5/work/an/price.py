import sys,io,contextlib
src=open('clattn/work/dagbase.py').read().replace('\nmain()','\n#main()')
sys.argv=['d','clmega/work/traces/mega15e-trace.tsv','1','3'] if len(sys.argv)<2 else ['d',*sys.argv[1:]]
exec(src)
import statistics as st
rt=lambda k:k.part=='routed' and k.layer<39
is_list=lambda k:rt(k) and k.n=='kfd_memcpy_u32' and role.get(k)!='side'
is_pub=lambda k:rt(k) and k.n=='gtt_pub_m6'
is_y=lambda k:k.r>0 and k.part=='chain' and k.n=='kfd_memcpy_u32' and role.get(k)=='wait'
is_side=lambda k:rt(k) and role.get(k)=='side'
is_w=lambda k:k.r>0 and k.part=='chain' and k.n=='p2p_wait_m6'
D1=set()
def has(k): return (k.layer,) in D1
V={
'P1 publish inside Down (+0.8 us)':lambda k,v:0. if has(k) and (is_pub(k) or is_side(k)) else v+.8 if rt(k) and k.n.startswith('down_row1') else v,
'P2 y copy inside the wait (+0.9)':lambda k,v:.9 if is_y(k) else v,
'P3 list copy gone':lambda k,v:0. if is_list(k) else v,
}
def comb(*n):
    def f(k,v):
        for x in n: v=V[x](k,v)
        return v
    return f
n=list(V); T={**V,'P1+P3':comb(n[0],n[2]),'P1+P2+P3':comb(*n)}
gu=lambda k:rt(k) and k.n.startswith('gu_'); 
T['P1+P2+P3 + gu+Down one launch (-2.6)']=lambda k,v:comb(*n)(k,v)-(2.6 if gu(k) else 0)
T['P1+P2+P3 + gu+Down (-2.6) + shared gu+Down (-2.6)']=lambda k,v:comb(*n)(k,v)-(2.6 if gu(k) or (k.part=='chain' and k.n in('dense_q5k_gu_row1','mixpair_gu')) else 0)
o={}
for x in res:
    N,dep,pure,role,Q,TT,first,ht,by=build(x)
    D1.clear(); D1.update({(k.layer,) for k in N if k.part=='routed' and k.n.startswith('down_row1')})
    b=span(N,dep,pure,Q,first,lambda q,i:True)[0]
    for a,f in T.items(): o.setdefault(a,[]).append(span(N,dep,{k:f(k,v) for k,v in pure.items()},Q,first,lambda q,i:True)[0]-b)
for a,v in o.items(): print(f'{st.mean(v):8.0f} us  {a}')
