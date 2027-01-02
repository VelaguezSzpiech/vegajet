"""bundle.py TRACE : the four written folds (dnpub, waitcopy, listwait of clrace5; obpub of onelayer) in today's one-row step, with leftovers, and what else would be needed. Same replay as whatif.py."""
import sys
f=sys.argv[1]; s=open('m1/whatif.py').read(); a=s.index("    host=lambda c:"); b=s.index("for k,v in L.items()")
new='''
    nxt={}; prv={}
    for q in Q.values():
        q=[k for k in q if k.s is not None]
        for i,k in enumerate(q): nxt[k]=q[i+1] if i+1<len(q) else None; prv[k]=q[i-1] if i else None
    LAY=lambda k:0<=k.layer<39
    dnp=lambda k:LAY(k) and k.part=='routed' and (k.n=='gtt_pub_m6' or side(k) or (k.r==0 and k.n=='kfd_memcpy_u32' and prv[k] and prv[k].n=='gtt_pub_m6'))
    wcp=lambda k:LAY(k) and yc(k); lst=lambda k:LAY(k) and rc(k)
    obp=lambda k:LAY(k) and k.r>0 and k.part=='chain' and k.n=='p2p_pub_m6'
    wt=lambda k:LAY(k) and k.r>0 and k.n=='p2p_wait_m6' and v_ok(k)
    v_ok=lambda k:pure[k]<15 # longer ones wait for index pieces, not for a flag
    def S(*w,res=0.8,extra=None):
        def g(k,v):
            for n in w:
                if n=='dnpub' and dnp(k) or n=='listwait' and lst(k) or n=='obpub' and obp(k): return min(v,res)
                if n=='waitcopy' and wcp(k): return min(v,1.2)
                if n=='waits' and wt(k): return v-min(3.,v/2)
                if n=='p8' and k.n.startswith(('dense_q5k','mixpair')) and k.part=='chain' and k.layer<40 and role.get(k) in('q_b','o_a o_b post'): return v*(19.2/25.0 if role[k]=='q_b' else 17.9/19.5)
                if n=='best' and gu(k): return min(v,float(ex[k.layer]['gate_up_MB_a_card'])*1e3/316)
            return v
        return g
    four=('dnpub','waitcopy','listwait','obpub')
    for n in four+('waits','p8'): go(n,S(n))
    go('A: the four folds',S(*four)); go('A at zero cost (bound)',S('dnpub','listwait','obpub','waitcopy',res=0.))
    go('A + waits 3 us shorter',S(*four,'waits')); go('B: A + dense p8',S(*four,'p8')); go('B + waits 3 us shorter',S(*four,'waits','p8'))
    go('B + waits + IQ1_S gate/up as fast as Q1_0',S(*four,'waits','p8','best'))
'''
sys.argv=['x',f]; exec(compile(s[:a].replace("f=sys.argv[1]; src=","src=")+new+s[b:],'b','exec'))
