# gg.py OUT  copies the small state tensors of two layers from the GGUF parts into OUT (raw bytes, for test_iq_state_m6)
import struct,sys,glob,os
D='/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/'; out=sys.argv[1]; pat=sys.argv[2] if len(sys.argv)>2 else None; os.makedirs(out,exist_ok=True)
S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def rd(f,n): return f.read(n)
def st(f): return rd(f,struct.unpack('<Q',rd(f,8))[0]).decode('utf8','replace')
def sk(f,t):
    if t==8: st(f)
    elif t==9:
        et,n=struct.unpack('<IQ',rd(f,12))
        if et==8:
            for _ in range(n): st(f)
        else: f.seek(S[et]*n,1)
    else: f.seek(S[t],1)
for p in sorted(glob.glob(D+'*.gguf')):
    with open(p,'rb') as f:
        rd(f,8); nt,nk=struct.unpack('<QQ',rd(f,16))
        for _ in range(nk): st(f); sk(f,struct.unpack('<I',rd(f,4))[0])
        T=[]
        for _ in range(nt):
            n=st(f); d=struct.unpack('<I',rd(f,4))[0]; dims=struct.unpack('<%dQ'%d,rd(f,8*d)); ty,off=struct.unpack('<IQ',rd(f,12)); T.append((n,dims,ty,off))
        base=(f.tell()+31)//32*32
        for n,dims,ty,off in T:
            if '.7.' not in n and '.21.' not in n: continue
            if pat=='ls' : print(n,dims,ty); continue
            if ty not in (0,30) : continue
            sz=(4 if ty==0 else 2)
            for x in dims: sz*=x
            if sz>8<<20: continue
            f.seek(base+off); open(out+'/'+n,'wb').write(f.read(sz))
