# waves.py FILE.co [NAME...]: VGPRs reserved in the kernel descriptor and the waves per SIMD they allow
import struct,sys
d=open(sys.argv[1],'rb').read(); so,=struct.unpack_from('<Q',d,40); es,n,_=struct.unpack_from('<HHH',d,58)
S=[struct.unpack_from('<IIQQQQIIQQ',d,so+i*es) for i in range(n)]
seen=set()
for h in S:
    if h[1]!=11: continue
    st=S[h[6]]
    for o in range(h[4],h[4]+h[5],24):
        nm,inf,oth,shn,val,sz=struct.unpack_from('<IBBHQQ',d,o); a=st[4]+nm; name=d[a:d.index(b'\0',a)].decode()
        if not name.endswith('.kd') or name in seen: continue
        seen.add(name); k=name[:-3]
        if sys.argv[2:] and k not in sys.argv[2:]: continue
        s=S[shn]; r1,=struct.unpack_from('<I',d,s[4]+val-s[3]+48); v=((r1&63)+1)*4; print(f'{k:32} vgpr reserved {v:3}  waves {min(10,256//v)}')
