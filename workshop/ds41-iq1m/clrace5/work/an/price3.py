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
    go('all three')
    for d in (2,4,6,8): go(f'all three, host path {d} us shorter',H2(d))
    for d in (8,2): go(f'all three, host path at most {d} us',H(d))
for a,v in o.items(): print(f'{st.mean(v):8.0f} us  {a}')
