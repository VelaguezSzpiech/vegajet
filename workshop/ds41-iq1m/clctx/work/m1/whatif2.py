"""whatif2.py TRACE : second set: glue launches, and matrices at rates that were MEASURED on the card. Same replay as whatif.py."""
import sys
f=sys.argv[1]; s=open('m1/whatif.py').read(); a=s.index("    host=lambda c:"); b=s.index("for k,v in L.items()")
new='''    host=lambda c:(lambda k,p,g:min(g,c) if g>0 else g)
    cp=lambda k:k.n=='kfd_memcpy_u32' and k.layer<40; pub=lambda k:k.n in('p2p_pub_m6','gtt_pub_m6'); wt=lambda k:k.n=='p2p_wait_m6'
    go('GLUE: all copies gone',lambda k,v:0. if cp(k) else v)
    go('GLUE: all separate pushes gone',lambda k,v:0. if pub(k) else v)
    go('GLUE: separate waits gone (the next kernel waits itself)',lambda k,v:0. if wt(k) else v)
    go('GLUE: copies, pushes, waits all gone',lambda k,v:0. if cp(k) or pub(k) or wt(k) else v)
    go('GLUE: the same, half of it',lambda k,v:v/2 if cp(k) or pub(k) or wt(k) else v)
    go('GLUE + host lag 4 us',lambda k,v:0. if cp(k) or pub(k) or wt(k) else v,host(4.))
    p8=lambda k,v:v*(19.2/25.0 if role[k]=='q_b' else 17.9/19.5) if k.n.startswith(('dense_q5k','mixpair')) and k.part=='chain' and k.layer<40 and role.get(k) in('q_b','o_a o_b post') else v
    go('dense layout p8 at its MEASURED one-row rates',p8)
    def fmt(k,v):   # every expert launch at the best rate that a format of its kind reaches on the card: gate/up 316 GB/s, Down 265 GB/s
        if gu(k): return min(v,float(ex[k.layer]['gate_up_MB_a_card'])*1e3/316)
        if dn(k): return min(v,3.1+float(ex[k.layer]['down_MB_a_card'])*1e3/310)
        return v
    go('experts: all formats at the best MEASURED rate',fmt)
    go('experts best rate + dense p8',lambda k,v:p8(k,fmt(k,v)))
    go('experts best rate + dense p8 + half of the glue',lambda k,v:v/2 if cp(k) or pub(k) or wt(k) else p8(k,fmt(k,v)))
    slow=lambda k:dn(k) and k.n=='down_m6_iq1s'
    go('IQ1_S Down in layers 23, 31, 32 with the one-row kernel',lambda k,v:min(v,20.8) if slow(k) else v)
    go('head and engram half',lambda k,v:v/2 if k.layer in(0,39,40) and k.n.startswith(('dense_q5k_m6','engram')) or (k.part=='routed' and k.n=='dense_q5k_row1') else v)
    O['every launch as early as its data allow, no launch faster'].append(base-span(N,dep,pure,Q,first,lambda q,i:False)[0]-ht)
    work={r:sum(v for k,v in pure.items() if k.r==r and not wt(k)) for r in(0,1,2)}
    for r in work: L[f'own work of card {r} (us per step, without waits)'].append(work[r])
'''
sys.argv=['x',f]; exec(compile(s[:a]+new+s[b:],'w2','exec'))
