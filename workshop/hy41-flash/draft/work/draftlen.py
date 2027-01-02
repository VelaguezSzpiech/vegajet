# What more drafts a round would bring. Stored reference drafts (all 7 positions, 4 texts) x pass times. Greedy, output always equal to plain decoding.
import numpy as np
V='/srv/dev/projects/hy41-flash/ffn/work/verify/accept-draft_%s.npz'
def load(t):
    z=np.load(V%t); return z['anchors'],z['tokens']==z['truth'],z['conf']
def cost(T,cap,d0,dslot): return lambda m: T[m]+d0+dslot*max(0,cap-3)
def run(t,cap,T,d0,dslot,rule):
    A,ok,cf=load(t); pos={int(a):i for i,a in enumerate(A)}; c=cost(T,cap,d0,dslot); tok=us=rounds=acc=0
    for s in range(8):                      # eight start offsets
        i=s
        while i<len(A):
            p=np.cumprod(cf[i,:cap]); m=rule(p,cf[i,:cap],c); a=0
            while a<m and ok[i,a]: a+=1
            tok+=a+1; us+=c(m); rounds+=1; acc+=a
            n=int(A[i])+a+1; j=i+1
            while j<len(A) and A[j]<n: j+=1
            i=j
    return tok/us*1e6, tok/rounds
def thr(x): return lambda p,cf,c: int(next((i for i,v in enumerate(cf) if v<x),len(cf)))
def best(rate): return lambda p,cf,c: int(max(range(len(p)+1),key=lambda m:1+p[:m].sum()-rate*c(m)))
def opt(t,cap,T,d0,ds):
    r=1.5e-4
    for _ in range(12): r=run(t,cap,T,d0,ds,best(r))[0]/1e6
    return run(t,cap,T,d0,ds,best(r))
base=[7868,10250,12595,14491]
S={'today (ram1b), +2000 us a row from 5 on':base+[14491+2000*i for i in range(1,5)],
   'tonight in the k-row pass (-600 ESTIMATE)':[x-600 for x in base]+[13891+2000*i for i in range(1,5)],
   'k-row pass much better: 7.3 ms + 1.2 a row':[7300+1200*i for i in range(8)],
   'ideal: 6.5 ms + 0.8 a row':[6500+800*i for i in range(8)]}
for n,T in S.items():
    print(n)
    for t in ('en','de','code','tool'):
        o=[]
        for cap in (3,5,7):
            a=run(t,cap,T,1600,150,thr(.8)); b=opt(t,cap,T,1600,150); f=run(t,cap,T,1600,150,lambda p,cf,c:len(p)); o.append(f'cap{cap} thr {a[0]:.0f} best {b[0]:.0f} ({b[1]:.2f}/round) all {f[0]:.0f}')
        print(f'  {t:5}','  | '.join(o))
