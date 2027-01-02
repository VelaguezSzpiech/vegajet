"""slots1m_steps.py: the same counts for the REAL draft step sequence (rows/keep of the new arm in prose2 at 12,480; the plain arm = one row). SIMULATED counts x MEASURED times.
Rejected rows take the experts of the word that really stands there (the experts of a wrong word are in no log). Slots ordered like the engine: smallest size that fits, own LRU per size."""
import slots1m as S,re,numpy as np,collections,sys
seq=[];on=0
for l in open('../../clprefill/work/cards/prose2.log'):
    m=re.match(r'SPEC STEP dspark-lazy-prune-new \S+@12480 s=(\d+) rows=(\d+) keep=(\d+) .*?ram=(\d+)',l)
    if m:
        if m[1]=='1': on+=1
        if on==1: seq.append((int(m[2]),int(m[3]),int(m[4])))
print('sequence',len(seq),'steps',sum(k for _,k,_ in seq),'words, RAM experts per step MEASURED %.2f'%np.mean([r for *_,r in seq]))
# cost of one RAM expert by rows: low = slope of the step time over the count (least of both arms and prose1+2), high = measured wait per expert. us
LOW={1:249,2:199,3:164,4:120,5:149,6:146}; HIGH={1:257,2:247,3:237,4:232,5:226,6:216}
def refs(v,skip,plain):
    out=[];p=0
    def add(p,k,on): out.append((on,k,[[(L,e) for e in dict.fromkeys(v[p:p+k,L].ravel().tolist()) if not S.H[L,e]] for L in range(40)]))
    while p+6<=skip: add(p,6,False); p+=6
    i=0
    while p<len(v):
        r,k=(1,1) if plain else seq[i%len(seq)][:2]; i+=1; add(p,min(r,len(v)-p),True); p+=k
    return out
def run(rf,cls):
    cls=sorted(cls); cs=[collections.OrderedDict() for _ in cls]; n=m=0;lo=hi=0.
    for on,r,s in rf:
        x=0
        for L in range(40):
            fit=[i for i,(z,_) in enumerate(cls) if z>=S.mb[L]-1e-3]
            for k in s[L]:
                h=[i for i in fit if k in cs[i]]
                if h: cs[h[0]].move_to_end(k); continue
                x+=1; i=next((i for i in fit if len(cs[i])<cls[i][1]),fit[0])
                if len(cs[i])>=cls[i][1]: cs[i].popitem(False)
                cs[i][k]=1
        if on: n+=1; m+=x; lo+=x*LOW[r]; hi+=x*HIGH[r]
    return m/n,lo/n/1e3,hi/n/1e3
B=S.BIG
def layouts(extra): # extra MB beside the 36 full slots
    o={'full size':[(B,36+int(extra/B))]}
    if extra:
        o['all 2.50 MB']=[(2.499,int(extra/2.499)),(B,36)]
        for a in(.3,.5,.7): o[f'{int(a*100)}% 2.50, rest 3.56']=[(2.499,int(extra*a/2.499)),(3.5636,int(extra*(1-a)/3.5636)),(B,36)]
        o['50% 2.50, rest 3.20']=[(2.499,int(extra*.5/2.499)),(3.195,int(extra*.5/3.195)),(B,36)]
    return o
kinds=['p12k','long','English short','other language']
for plain in (False,True) if __name__=="__main__" else ():
    RF={n:refs(v,s,plain) for n,(v,s) in S.T.items()}; base=None
    print('== '+('plain, one row' if plain else 'draft step sequence')+' | experts per step, wait ms per step low..high; gain against 36 slots low..high')
    for extra in(0,133,164,133+542,133+693,909):
        for name,c in layouts(extra).items():
            r={n:run(RF[n],c) for n in S.T}; base=base or r; t=[]
            for k in kinds:
                z=[n for n in S.T if S.kind(n)==k]; f=lambda i:np.mean([r[n][i] for n in z]); g=lambda i:np.mean([base[n][i]-r[n][i] for n in z]); t.append(f'{k} {f(0):.2f} {f(1):.2f}..{f(2):.2f} gain {g(1):+.2f}..{g(2):+.2f}')
            print(f'+{extra:3} MB {name:24} n={"+".join(str(x[1]) for x in c):11} | '+' | '.join(t)+' | texts worse %d'%sum(r[n][2]>base[n][2]+1e-9 for n in S.T),flush=True)
