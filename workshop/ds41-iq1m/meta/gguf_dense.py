import struct,glob,re,collections,sys
T={0:'F32',1:'F16',30:'BF16',8:'Q8_0'}; S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
c=collections.Counter(); ex={}; tot=0
def rs(f): return f.read(struct.unpack('<Q',f.read(8))[0]).decode('utf8','replace')
def skip(f,t):
    if t==8: rs(f)
    elif t==9:
        a,n=struct.unpack('<IQ',f.read(12))
        if a==8:
            for _ in range(n): rs(f)
        else: f.seek(S[a]*n,1)
    else: f.seek(S[t],1)
for p in sorted(glob.glob(sys.argv[1])):
    f=open(p,'rb'); assert f.read(4)==b'GGUF'; v,nt,nk=struct.unpack('<IQQ',f.read(20)); al=32
    for _ in range(nk):
        k=rs(f); t=struct.unpack('<I',f.read(4))[0]
        if k=='general.alignment': al=struct.unpack('<I',f.read(4))[0]
        else: skip(f,t)
    I=[]
    for _ in range(nt):
        n=rs(f); d=struct.unpack('<I',f.read(4))[0]; dim=struct.unpack(f'<{d}Q',f.read(8*d)); ty,of=struct.unpack('<IQ',f.read(12)); I.append((of,n,dim,ty))
    I.sort()
    for a,b in zip(I,I[1:]):   # the last tensor of a shard has no successor here
        z=b[0]-a[0]; k=re.sub(r'\d+','N',a[1],count=1); c[k]+=z; ex[k]=(a[2],T.get(a[3],a[3]))
    print(p[-22:],nt,'tensors, last:',I[-1][1:] if I else None)
for k,v in c.most_common(45):
    if '_exps' not in k: print(f'{v/2**30:7.3f} GiB {k} {ex[k]}')
print('non-expert',round(sum(v for k,v in c.items() if '_exps' not in k)/2**30,2),'expert',round(sum(v for k,v in c.items() if '_exps' in k)/2**30,2))
