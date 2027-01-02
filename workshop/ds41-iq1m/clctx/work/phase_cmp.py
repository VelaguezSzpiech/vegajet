# phase_cmp.py NEAR.tsv FAR.tsv [arm]: one row. Time per step while a kernel class runs on the pacing card, and packet time per kernel and card, near against far
import sys,collections,statistics as st
A=sys.argv; exec(open('idle_layer.py').read().split('\nfor f in files:')[0].replace("sys.argv,files=sys.argv[:1],sys.argv[1:]","files=[]"))
def get(f,arm):
    L=[(c,e) for c,e in load(f) if e]
    n=len(L)//2; return L
import re
def table(f,sel):
    R=[]
    for c,ev in load(f):
        if not ev or not sel(ev): continue
        K=collections.Counter(); 
        for s,t,q,n in ev: K[(q,n)]+=t-s
        # exclusive ground: at each instant, charge the wall to card 0's running launch, else to 'card0 waits'
        e0=sorted((s,t,n) for s,t,q,n in ev if q==0 and n!='p2p_wait_m6'); lo=min(s for s,_,_,_ in ev); hi=max(t for _,t,_,_ in ev)
        W=collections.Counter(); cur=lo
        for s,t,n in e0:
            if s>cur: W['(card 0 waits)']+=s-cur; cur=s
            if t>cur: W[n]+=t-cur; cur=t
        W['(card 0 waits)']+=max(0,hi-cur)
        R.append((hi-lo,K,W))
    m=lambda g:{k:sum(r[g][k] for r in R)/len(R) for k in set().union(*[r[g] for r in R])}
    return len(R),sum(r[0] for r in R)/len(R),m(1),m(2)
is_chain=lambda ev:any('long_sel' in e[3] for e in ev)
n,a,ka,wa=table(A[1],lambda ev:True); m,b,kb,wb=table(A[2],is_chain)
print(f'near {n} steps {a:.0f} us, far (chain) {m} steps {b:.0f} us, +{b-a:.0f}')
print('wall by what card 0 runs, far-near:'); [print(f'  {wb.get(k,0)-wa.get(k,0):8.0f}  {wa.get(k,0):7.0f} -> {wb.get(k,0):7.0f}  {k}') for k in sorted(set(wa)|set(wb),key=lambda k:-abs(wb.get(k,0)-wa.get(k,0)))[:22]]
print('packet time per card, far-near:'); [print(f'  {kb.get(k,0)-ka.get(k,0):8.0f}  {ka.get(k,0):7.0f} -> {kb.get(k,0):7.0f}  card {k[0]} {k[1]}') for k in sorted(set(ka)|set(kb),key=lambda k:-abs(kb.get(k,0)-ka.get(k,0)))[:26]]
