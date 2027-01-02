# prep_vals.py OUT   weighted latents for hy41_prefill_rows64_probe: random cache and probabilities (0 where a token must not see), factors, sums in double. Window 22 heads at 5120, sparse 11 heads at 1920, 128 rows.
import sys,struct,numpy as np; f=open(sys.argv[1],'wb'); r=np.random.default_rng(5); G=4
def put(n,a): a=np.ascontiguousarray(a); f.write(struct.pack('<16sQ',n.encode(),a.nbytes)); f.write(a.tobytes())
for name,sp,pos,nh,W in (('vals_window',0,5120,22,9),('vals_sparse',1,1920,11,32)):
    rows=pos+128 if sp else 1024; cache=r.normal(0,1,rows*576).astype('f2'); P=np.arange(W*64); e=r.random((G,nh,W*64,32)).astype('f4'); fa=(r.random((G,nh,W,32))*.01).astype('f4'); ref=np.empty((128,nh*512))
    for g in range(G):
        p0=pos+g*32; first=0 if sp or p0<512 else p0-512; p=first+P
        for t in range(32): e[g,:,~((p<=p0+t)&(bool(sp)|(p+512>p0+t))),t]=0
        q=p[p<p0+32]; c=(cache.reshape(-1,576,4).transpose(0,2,1).reshape(-1,576)[q] if sp else cache.reshape(1024,576)[q&1023])[:,:512].astype('f8')
        for h in range(nh): ref[g*32:g*32+32,h*512:h*512+512]=(c.T@(e[g,h,:len(q)].astype('f8')*np.repeat(fa[g,h].astype('f8'),64,0)[:len(q)])).T
    put('w'+name,cache); put('e'+name,e); put('f'+name,fa); put('r'+name,ref); print(name,cache.nbytes,e.nbytes,float(np.abs(ref).mean()))
