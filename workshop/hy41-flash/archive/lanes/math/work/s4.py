import gg,numpy as np
f=lambda n:gg.rows(n,0,int(np.prod(gg.T[n][0][1:]))).copy().view(np.float32)
print([ (n,gg.T[n][:2]) for n in gg.T if n.startswith('blk.1.')])
sk=[];bi=[]
for l in range(42):
    n=[x for x in gg.T if x.startswith('blk.%d.'%l) and 'sink' in x]
    if n: sk.append(f(n[0]).ravel())
    n=[x for x in gg.T if x.startswith('blk.%d.'%l) and 'exp_probs' in x]
    if n: bi.append(f(n[0]).ravel())
print('sinks min/max per layer',[(round(float(a.min()),1),round(float(a.max()),1)) for a in sk])
print('router bias min/max',[(round(float(a.min()),2),round(float(a.max()),2)) for a in bi])
# per-head strength of v_b (all heads) in 4 layers
for l in (0,2,20,41):
    d=gg.T['blk.%d.attn_v_b.weight'%l][0];H=d[2]if len(d)>2 else d[1]//256
    s,q=gg.q8('blk.%d.attn_v_b.weight'%l,0,H*256);w=(q*s.view(np.float16).astype(np.float32)[:,:,None]).reshape(H,-1)
    n=np.linalg.norm(w,axis=1);print('layer',l,'v_b head norms min/med/max',n.min(),np.median(n),n.max())
