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
W.tofile('lr/W.f32')
