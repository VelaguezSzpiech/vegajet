import numpy as np,json,struct,sys,os,time
os.environ.setdefault('OMP_NUM_THREADS','8')
G='/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf'
f=open(G,'rb')
def rd(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def s(): return f.read(rd('Q')).decode('utf8','replace')
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t==8: return s()
    if t==9:
        et=rd('I'); n=rd('Q')
        if et==8: return [s() for _ in range(n)] and None
        f.seek(SZ[et]*n,1); return None
    b=f.read(SZ[t]); return int.from_bytes(b,'little')
assert f.read(4)==b'GGUF'; rd('I'); nt=rd('Q'); nk=rd('Q'); al=32
for _ in range(nk):
    k=s(); v=val(rd('I'))
    if k=='general.alignment': al=v
T={}
for _ in range(nt):
    n=s(); d=[rd('Q') for _ in range(rd('I'))]; ty=rd('I'); o=rd('Q'); T[n]=(d,ty,o)
base=(f.tell()+al-1)//al*al
d,ty,o=T['output.weight']; print(d,ty)
m=np.memmap(G,np.uint8,'r',base+o,(d[1],d[0]//32,34))
W=np.empty((d[1],d[0]),np.float32)
for a in range(0,d[1],8192):
    b=np.array(m[a:a+8192]); sc=b[:,:,:2].copy().view(np.float16).astype(np.float32); W[a:a+8192]=(b[:,:,2:].view(np.int8)*sc).reshape(-1,d[0])
t=time.time(); C=np.zeros((d[0],d[0]),np.float32); mu=W.mean(0)
for a in range(0,d[1],16384): x=W[a:a+16384]-mu; C+=x.T@x
w,V=np.linalg.eigh(C.astype(np.float32)); w=w[::-1]; V=V[:,::-1].astype(np.float32); print('eig',time.time()-t)
c=np.cumsum(w)/w.sum(); print('variance kept',{r:round(float(c[r-1]),3) for r in (128,256,384,512,768,1024,1536)})
H=np.concatenate([np.load(p+'/final.npy') for p in ('real40_v20',)]).astype(np.float32); print(H.shape)
full=H@W.T; top=full.argmax(1); print('argmax beyond 32768:',np.mean(top>=32768))
for r in (128,256,384,512,768,1024):
    P=W@V[:,:r]; q=(H@V[:,:r])@P.T
    # better: weight by hidden covariance is possible once more hidden rows exist
    rank=(q>q[np.arange(len(q)),top][:,None]).sum(1); print(r,'recall@1/16/64/256',[round(float(np.mean(rank<k)),3) for k in (1,16,64,256)],'bytes/card MB',262144*r*1.06/3e6)
