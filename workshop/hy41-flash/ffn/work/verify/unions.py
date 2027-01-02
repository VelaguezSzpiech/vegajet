"""Distinct experts of k consecutive rows, per layer, from real routes. Also the per-card share (kWhole: every card computes its third of each expert)."""
import numpy as np, collections, json, sys
G='/srv/dev-bulk/builds/hy41/ref/golden/exact/'; P=14
sets={}
for n in ('en','de','code','tool','draft_en','draft_code','long'):
    a=np.loadtxt(G+n+'.experts.tsv',skiprows=1,dtype=int,ndmin=2); pos=a[:,1]; sets[n]={}
    for l in range(1,42):
        m=a[a[:,0]==l]; m=m[np.argsort(m[:,1],kind='stable')]
        _,i=np.unique(m[:,1],return_index=True); m=m[i]
        sets[n][l]=(m[:,1],m[:,3:])
def table(n,lo,hi,ks=(1,2,3,4,5,6,7,8)):
    out={}
    for k in ks:
        tot=0; mult=collections.Counter(); steps=0
        for l,(p,ids) in sets[n].items():
            s=[i for i in range(len(p)-k+1) if lo<=p[i]<hi and p[i+k-1]==p[i]+k-1]; 
            if not s: continue
            u=np.mean([len(np.unique(ids[i:i+k])) for i in s]); tot+=u
            c=collections.Counter()
            for i in s[::max(1,len(s)//200)]:
                c.update(collections.Counter(np.unique(ids[i:i+k],return_counts=True)[1].tolist()))
            z=len(s[::max(1,len(s)//200)])
            for a,b in c.items(): mult[a]+=b/z
        out[k]=(tot/41,{a:round(b/41,2) for a,b in sorted(mult.items())})
    return out
res={}
for n,lo,hi in (('draft_en',30,300),('draft_code',30,300),('tool',50,220),('long',60,140),('long',1100,1250)):
    t=table(n,lo,hi); res[f'{n}:{lo}-{hi}']=t
    print(f'{n} {lo}-{hi}: distinct per layer '+'  '.join(f'k{k} {v[0]:.1f} ({v[0]/16:.2f}x)' for k,v in t.items()))
    print('   k=8 experts used by r rows:',t[8][1])
json.dump({a:{k:v[0] for k,v in t.items()} for a,t in res.items()},open('unions.json','w'),indent=1)
