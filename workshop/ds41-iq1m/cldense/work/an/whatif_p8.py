"""whatif_p8.py TRACE ROWS ARM: step with the p8 kernels, queue order as measured. Launch time x simulated ratio new/old per shape; cards 1 and 2 take the
ratios of card 0 (other shapes not simulated). Six rows, card 0: the state mix leaves the q_b launch and costs MIX us of its own."""
import sys,statistics as st
F,R,ARM=sys.argv[1],int(sys.argv[2]),sys.argv[3]; MIX=float(sys.argv[4]) if len(sys.argv)>4 else 8.
src=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read(); sys.argv=['d',F,str(R),ARM]; exec(src)
RT={6:{'q_b':32.00/48.59,'o_a':30.71/41.53,'o_b':37.28/49.17},1:{'q_b':16.96/23.02,'o_a':14.85/17.19,'o_b':16.85/20.49}}[R]
al=lambda q,i:True; out={}; T={}
for x in res:
    N,dep,pure,role,Q,TT,first,ht,by=build(x); kind={}
    for r in (0,1,2):
        for l in range(40):
            d=[k for k in by[r,l,'chain'] if k.n.startswith(('dense_q5k','mixpair_m6_q5'))]
            for k in d:
                if role.get(k)=='q_b': kind[k]='q_b'
            i=[k for k in d if role.get(k)=='o_a o_b post']
            if len(i)>=2: kind[i[0]]='o_a'; kind[i[1]]='o_b'
    for k,n in kind.items(): T.setdefault((k.r,n,k.n),[]).append(pure[k])
    def f(k,v,sel):
        n=kind.get(k)
        if n not in sel: return v
        return v*RT[n]+(MIX if k.n.startswith('mixpair') else 0)
    go=lambda sel: span(N,dep,{k:f(k,v,sel) for k,v in pure.items()},Q,first,al)[0]+ht
    for n,s in dict(base=[],q_b=['q_b'],o_a=['o_a'],o_b=['o_b'],all=list(RT)).items(): out.setdefault(n,[]).append(go(s))
b=st.mean(out['base'])
for n,v in out.items(): print(f'{n:6}{st.mean(v):9.0f}{st.mean(v)-b:+8.0f}')
for k,v in sorted(T.items()): print(k,len(v),'median us',round(st.median(v),2))
