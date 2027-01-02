import gg,numpy as np,time
def bf(b): return (b.copy().view(np.uint16).astype(np.uint32)<<16).view(np.float32)
g=lambda n:gg.rows(n,0,int(np.prod(gg.T[n][0][1:])))
# 1 router whole-tensor BF16 proof
bad=0;tot=0;ex=[]
for l in range(1,42):
    v=g('blk.%d.ffn_gate_inp.weight'%l).copy().view(np.uint32);bad+=((v&0xffff)!=0).sum();tot+=v.size
print('router F32 values with nonzero low 16 bits',bad,'of',tot)
for n in ('blk.5.hc_attn_scale.weight','output_norm.weight','blk.5.ffn_norm.weight'):
    if n in gg.T: v=g(n).copy().view(np.float32).ravel();print(n,gg.T[n][:2],'rms %.4f min %.4f max %.4f |.|_2 %.2f'%(np.sqrt((v*v).mean()),v.min(),v.max(),np.linalg.norm(v)))
on=g('output_norm.weight').copy().view(np.float32).ravel()
# 2 output matrix
D=3072;V=120832;import hashlib
seen={};dup=0;zero=0;nr=[];res={k:[] for k in ('i8row','i8blk','i6row','i5row','i4row','i4blk')};exc=0;emin=0
rng=np.random.default_rng(1);typ=on*rng.standard_normal(D).astype(np.float32);typ*=1;hn=np.linalg.norm(typ);A=[]
def q(w,b,ax):
    m=(1<<(b-1))-1;s=np.abs(w).max(-1,keepdims=True)/m+1e-30;return w-np.clip(np.rint(w/s),-m,m)*s
for r in range(0,V,4096):
    b=gg.rows('output.weight',r,min(4096,V-r));h=b.copy().view(np.uint16)
    for i in range(len(b)):
        k=hashlib.blake2b(b[i].tobytes(),digest_size=8).digest();dup+=k in seen;seen[k]=r+i
    zero+=(~h.any(1)).sum()
    e=(h>>7)&255;exc+=(e<110).sum()
    w=bf(b).reshape(len(b),D);nr.append(np.linalg.norm(w,axis=1))
    for nm,bi,bl in (('i8row',8,0),('i8blk',8,32),('i6row',6,0),('i5row',5,0),('i4row',4,0),('i4blk',4,32)):
        x=w if not bl else w.reshape(len(b),-1,bl);d=q(x,bi,-1).reshape(len(b),D)
        res[nm].append(np.sqrt((d*d*(on*on)).sum(1))) # sigma of the error for a random-direction h
nr=np.concatenate(nr);print('output: duplicate rows',dup,'zero rows',zero,'row norm pct',np.percentile(nr,[0,1,50,99,100]).round(3))
print('exponents below 110 (BF12 exceptions)',exc,'share',exc/V/D,'| typical |h|',hn,'upper |h|',np.abs(on).max()*D**.5)
for k,v in res.items():
    v=np.concatenate(v);print(k,'logit error sigma: median %.4f p99 %.4f max %.4f ; Cauchy bound (x sqrt D=55.4): median %.3f'%(np.median(v),np.percentile(v,99),v.max(),np.median(v)*D**.5))
