#!/usr/bin/env python3
"""Words per step that 120/150/170 tok/s need. Recorded drafts of six prose texts (clprose/work/cache/all16.npz, 155 anchors each), whole-step times with draft and commit.
Better draft model: every wrong word becomes right with chance q and the confidence knows it (p -> p+(1-p)q); the words behind it are drawn from places of the same text that really reached that slot. DERIVED."""
import numpy as np,random
z=np.load('../../clprose/work/cache/all16.npz'); P=[f'prose{i}' for i in range(1,7)]
def fuse(c,m):
    c=np.clip(c,1e-4,1-1e-4); return 1/(1+np.exp(-(-.7399+.7782*np.log(c/(1-c))+.5061*np.clip(m,0,40))))
D={}
for n in P:
    g=lambda f:z[f'{n}/{f}']
    truth=g('ids')[g('a')[:,None]+np.arange(1,6)]; ok=g('lin_id')[:,:,0]==truth; p=fuse(g('lin_conf'),g('lin_val')[:,:,0]-g('lin_val')[:,:,1]); D[n]=(ok,p)
sav=[0,.806,.816,.998,1.334,1.026]
A12=[np.mean(x) for x in ((15.47,15.35,15.88,15.77),(22.23,22.30,23.13,22.26),(24.89,24.72,26.19,25.49),(29.69,29.37,30.53,29.62),(34.45,37.23,35.57,35.02),(39.96,39.97,41.29,40.87))]
COST={'A 12.5K words, with RAM waits (prose1 medians, MEASURED, minus whole1)':[a-b for a,b in zip(A12,sav)],
 'B 1,200 words, NO wait for RAM experts (whole1 arm 1 + 2.74 ms outside the pass)':[x+2.74 for x in (11.22,16.53,19.07,22.98,26.15,29.41)]}
def better(ok,p,q,rng): # calibrated: a word the draft trusts with p is right with p+(1-p)q afterwards
    ok=ok.copy(); p=p.copy(); n=len(ok); pre=np.concatenate([np.ones((n,1),bool),np.cumprod(ok,1).astype(bool)[:,:-1]],1)
    pool=[[(ok[i,j],p[i,j]) for i in range(n) if pre[i,j]] for j in range(5)]
    for i in range(n):
        fresh=False; dead=False
        for j in range(5):
            if fresh and not dead: ok[i,j],p[i,j]=pool[j][rng.randrange(len(pool[j]))]
            if not dead and not ok[i,j]:
                if rng.random()<q: ok[i,j]=True; fresh=True
                else: dead=True
    return ok,p+(1-p)*q
def run(V,q,seeds=12,know=False):
    tok=ms=st=0; hit=np.zeros(5); seen=np.zeros(5); fixed=[0,0]
    lam=1/V[0]
    for it in range(4 if not know else 4):
        tok=ms=st=0; hit[:]=0; seen[:]=0; fixed=[0,0]
        for s in range(seeds if q else 1):
            rng=random.Random(s)
            for n in P:
                ok,p=better(*D[n],q,rng) if q else D[n]
                ac=np.cumprod(ok,1).sum(1)
                for j in range(5):
                    r=ac>=j; seen[j]+=r.sum(); hit[j]+=(ac>j).sum()
                i=0
                while i<len(ac): fixed[0]+=1+ac[i]; fixed[1]+=1; i+=1+ac[i]
                i=0
                while i<len(ac):
                    if know: e=1+np.minimum(np.arange(6),ac[i])
                    else: e=1+np.concatenate([[0],np.cumsum(np.cumprod(p[i]))])
                    k=int(np.argmax(e-lam*np.array(V))); g=1+min(k,ac[i]); tok+=g; ms+=V[k]; st+=1; i+=g
        lam=tok/ms
    return 1000*tok/ms,tok/st,fixed[0]/fixed[1],hit/seen
if __name__=='__main__':
    for name,V in COST.items():
        print(name); print('  ms per step at 1 to 6 rows:',' '.join(f'{v:.1f}' for v in V),'| all words right at 2..6 rows:',' '.join(f'{1000*(k+1)/V[k]:.0f}' for k in range(1,6)),'tok/s')
        for q in (0,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,1):
            t,w,f,h=run(V,q); print(f'  q={q:.2f}: {t:6.1f} tok/s, {w:.2f} words per step by the rule, {f:.2f} at depth five, right per position '+' '.join(f'{x:.2f}' for x in h)+(f' | rows chosen with the future known {run(V,q,4,True)[0]:.0f}' if q in (0,.5) else ''))
        for goal in (120,150,170):
            lo,hi=0,1.
            if run(V,1.)[0]<goal: print(f'  {goal} tok/s: out of reach, even with every word right {run(V,1.)[0]:.0f}'); continue
            for _ in range(8):
                m=(lo+hi)/2; lo,hi=(m,hi) if run(V,m,6)[0]<goal else (lo,m)
            t,w,f,h=run(V,hi); print(f'  {goal} tok/s: q={hi:.2f}, {w:.2f} words per step by the rule, {f:.2f} at depth five, right per position '+' '.join(f'{x:.2f}' for x in h))
    # today's p12k after whole1, from the counted steps
    for steps,tot,ms in (([30,14,22,9,4,6],191,191*10.493),([31,16,24,8,2,6],191,191*10.367),([17,13,17,9,4,10],191,191*9.721),([20,11,14,10,4,10],191,191*9.273)):
        s=sum(a*b for a,b in zip(steps,sav)); print(f'p12k run: {1000*tot/ms:.1f} tok/s MEASURED, with whole1 {1000*tot/(ms-s):.1f} DERIVED, {tot/sum(steps):.2f} words per step')
