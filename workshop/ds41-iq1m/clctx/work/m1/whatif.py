"""whatif.py TRACE : one-row step, arm 1. Replay with the true dependencies (clattn/work/dagbase.py), one structure changed at a time. DERIVED; replay against the step: see 'measured'."""
import sys,collections,statistics as st,csv
f=sys.argv[1]; src=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read(); sys.argv=['d',f,'1','1']; exec(src)
allq=lambda q,i:True; O=collections.defaultdict(list); L=collections.defaultdict(list)
ex={int(r['layer']):r for r in csv.DictReader(open('/srv/dev/projects/ds41-iq1m/mri/mri_experts.csv'))}; BW=842.
fl=lambda mb: mb*1e6/BW/1e3  # us
gu=lambda k:k.part=='routed' and k.n.startswith('gu_'); dn=lambda k:k.part=='routed' and k.n.startswith('down_')
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x); base=span(N,dep,pure,Q,first,allq)[0]+ht; O['measured'].append(T-base); O['replay step'].append(base)
    rc=lambda k:k.part=='routed' and k.layer<39 and k.n=='kfd_memcpy_u32' and role[k]!='side'
    side=lambda k:role.get(k)=='side'; yc=lambda k:k.r>0 and k.part=='chain' and k.n=='kfd_memcpy_u32' and role[k]=='wait'
    for k in N:
        if rc(k):
            g=[g for p,g in dep[k] if g>0]
            if g: L['router end to first expert enqueue, card %d'%k.r].append(g[0])
            L['task copy, card %d'%k.r].append(pure[k])
        if side(k): L['side copy'].append(pure[k])
        if yc(k): L['y copy'].append(pure[k])
    def go(name,f=lambda k,v:v,lg=None,off=()):
        p2={k:max(0.,f(k,v)) for k,v in pure.items()}; D=dep if lg is None else {k:[(p,lg(k,p,g)) for p,g in v] for k,v in dep.items()}
        Q2={r:[k for k in q if k.s is not None and role.get(k) not in off] for r,q in Q.items()}
        O[name].append(base-span(N,collections.defaultdict(list,D),p2,Q2,first,allq)[0]-ht)
    host=lambda c:(lambda k,p,g:min(g,c) if g>0 else g)
    dense=lambda k:k.n.startswith(('dense_q5k','mixpair')) and k.part=='chain' and k.layer<40 and role.get(k) in('q_b','o_a o_b post')
    for c in (0.,4.,8.): go(f'host: router end to experts at most {c:.0f} us',lg=host(c))
    go('task copy gone',lambda k,v:0. if rc(k) else v)
    for c in (0.,4.,8.): go(f'HOST OUT: lag {c:.0f} us + task copy gone',lambda k,v:0. if rc(k) else v,host(c))
    go('y copy and side copy gone',lambda k,v:0. if yc(k) or side(k) else v)
    go('experts gate/up at read floor + 3.1 us',lambda k,v:min(v,3.1+fl(float(ex[k.layer]['gate_up_MB_a_card']))) if gu(k) else v)
    go('experts Down at read floor + 3.1 us',lambda k,v:min(v,3.1+fl(float(ex[k.layer]['down_MB_a_card']))) if dn(k) else v)
    go('experts both at read floor + 3.1 us',lambda k,v:min(v,3.1+fl(float(ex[k.layer]['gate_up_MB_a_card']))) if gu(k) else min(v,3.1+fl(float(ex[k.layer]['down_MB_a_card']))) if dn(k) else v)
    F={'o_ab':821.9/1631.5,'q_b':456.6/905.6}
    go('dense q_b, o_a, o_b at read floor + 3.1 us',lambda k,v:min(v,3.1+v*(F['q_b'] if role[k]=='q_b' else F['o_ab'])) if dense(k) else v)
    go('dense o_a and o_b in one launch, 5 us less a layer',lambda k,v:v-2.5 if dense(k) and role[k]!='q_b' else v)
    go('attention core 40 % shorter',lambda k,v:v*.6 if k.n.startswith('csa_m') else v)
    go('posts of card 0 half',lambda k,v:v/2 if k.r==0 and k.n in POST else v)
    go('shared expert beside the routed ones, free',off=('shared',))
    go('router beside the shared expert, free',off=('router',))
    go('q_b beside the index work, free',off=('q_b',))
    go('compressor beside the rest, free',off=('compressor',))
    ff=lambda k:k.part=='routed' or role.get(k) in('router','shared')
    go('whole feed-forward half 20 % shorter',lambda k,v:v*.8 if ff(k) else v)
    go('HOST OUT 4 us + y copy gone + shared beside',lambda k,v:0. if rc(k) or yc(k) else v,host(4.),('shared',))
    go('index chain gone',lambda k,v:0. if role.get(k) in('index','compressor') else v)
for k,v in L.items(): print(f'{k}: median {st.median(v):.1f} us, 10/90 % {sorted(v)[len(v)//10]:.1f}/{sorted(v)[len(v)*9//10]:.1f}, launches {len(v)//len(res)}')
print(f"replay step {st.mean(O.pop('replay step')):.0f} us, measured {st.mean(O.pop('measured')):+.0f}")
for k,v in sorted(O.items(),key=lambda a:-st.mean(a[1])): print(f'{st.mean(v):7.0f}  {min(v):7.0f}..{max(v):.0f}  {k}')
