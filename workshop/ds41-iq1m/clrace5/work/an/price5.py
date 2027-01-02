import io,contextlib
s=open('/srv/dev/projects/ds41-iq1m/clrace5/work/an/price.py').read()
a,b=s.split("o={}\n",1)
exec(a)
o={}; base=comb(*n); hg=[]
def H(x): return lambda k,p,g:min(g,x) if g>0 else g
def H2(d): return lambda k,p,g:max(0.,g-d) if g>0 else g
for x in res:
    N,dep,pure,role,Q,TT,first,ht,by=build(x)
    D1.clear(); D1.update({(k.layer,) for k in N if k.part=='routed' and k.n.startswith('down_row1')})
    on=lambda q,i:True
    b0=span(N,dep,pure,Q,first,on)[0]; pv={k:base(k,v) for k,v in pure.items()}
    import collections
    def go(name,h=None):
        d2=dep if h is None else collections.defaultdict(list,{k:[(p,h(k,p,g)) for p,g in v] for k,v in dep.items()})
        o.setdefault(name,[]).append(span(N,d2,pv,Q,first,on)[0]-b0)
    lag=[max((g for p,g in dep[k]),default=0) for k in N if k.part=='routed' and k.n.startswith('gu_')]; print('router end to enqueue of gate/up, us: median',round(st.median(lag),1),'min',round(min(lag),1),'max',round(max(lag),1))
    def go2(name,g,d):
        pv2={k:v-(g if gu(k) else 0) for k,v in pv.items()}
        d2=collections.defaultdict(list,{k:[(p,max(0.,x-d) if gu(k) and x>0 else x) for p,x in v] for k,v in dep.items()})
        o.setdefault(name,[]).append(span(N,d2,pv2,Q,first,on)[0]-b0)
    for g in (0,1.6,2.6,4,5.4):
        for d in (0,4,6): go2(f'all three + shared Down and routed gate/up in one launch: {g} us per pair, list ready {d} us earlier',g,d)
for a,v in o.items(): print(f'{st.mean(v):8.0f} us  {a}')
