# packstats.py : tensor types in the IQ1_S pack and how far the expert weights compress without loss (samples)
import sys,glob,collections,zlib,shutil,subprocess,math,random
import numpy as np
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/iq1s/src/tools')
import struct
def read(f):
    h=open(f,'rb'); assert h.read(4)==b'GGUF'; struct.unpack('<I',h.read(4)); nt,nk=struct.unpack('<QQ',h.read(16))
    s=lambda:h.read(struct.unpack('<Q',h.read(8))[0])
    SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def val(t):
        if t==8: return s()
        if t==9:
            et,n=struct.unpack('<IQ',h.read(12))
            if et==8:
                for _ in range(n): s()
            elif et==9:
                for _ in range(n): val(9)
            else: h.seek(SZ[et]*n,1)
            return None
        return h.read(SZ[t])
    meta={}
    for _ in range(nk):
        k=s(); t,=struct.unpack('<I',h.read(4)); meta[k]=val(t)
    T=[]
    for _ in range(nt):
        n=s().decode(); nd,=struct.unpack('<I',h.read(4)); dims=struct.unpack('<%dQ'%nd,h.read(8*nd)); ty,off=struct.unpack('<IQ',h.read(12)); T.append((n,dims,ty,off))
    al=struct.unpack('<I',meta.get(b'general.alignment',struct.pack('<I',32)))[0]; base=(h.tell()+al-1)//al*al
    return T,base,meta
allT=[]
for f in sorted(glob.glob('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf')):
    T,base,meta=read(f)
    import os
    offs=sorted(o for _,_,_,o in T)+[os.path.getsize(f)-base]
    nxt={offs[i]:offs[i+1] for i in range(len(offs)-1)}
    for n,d,ty,o in T: allT.append((n,d,ty,f,base+o,nxt[o]-o))
by=collections.Counter(); cnt=collections.Counter()
for n,d,ty,f,o,sz in allT:
    k=('expert' if ('_exps' in n) else 'other', ty); by[k]+=sz; cnt[k]+=1
print('bytes by (class, ggml type):',{k:(cnt[k],'%.2f GB'%(v/1e9)) for k,v in sorted(by.items())})
random.seed(3)
ex=[t for t in allT if '_exps' in t[0] and t[5]>4_000_000]
for ty in sorted({t[2] for t in ex}):
    cand=[t for t in ex if t[2]==ty]; pick=random.sample(cand,min(6,len(cand))); raw=0; z=0; zz=0; hist=np.zeros(256); trit=None
    for n,d,_,f,o,sz in pick:
        h=open(f,'rb'); h.seek(o+random.randrange(max(1,sz-4_000_000))//32*32); b=h.read(4_000_000)
        raw+=len(b); z+=len(zlib.compress(b,6)); p=subprocess.run(['zstd','-19','-c','-q'],input=b,capture_output=True).stdout; zz+=len(p); hist+=np.bincount(np.frombuffer(b,'u1'),minlength=256)
    pr=hist/hist.sum(); H=-(pr[pr>0]*np.log2(pr[pr>0])).sum()
    print('type',ty,'sample %.0f MB: zlib %.3f, zstd-19 %.3f of the size, byte entropy %.3f of 8 bits'%(raw/1e6,z/raw,zz/raw,H))
