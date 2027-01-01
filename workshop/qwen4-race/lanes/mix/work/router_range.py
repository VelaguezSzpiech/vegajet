# Read router metadata and reduce in place. No model copies.
from pathlib import Path
import struct,numpy as np
p=next(Path('/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit').glob('*.gguf'))
f=p.open('rb');magic,ver,nt,nk=struct.unpack('<4sIQQ',f.read(24));assert magic==b'GGUF' and ver==3
u32=lambda:struct.unpack('<I',f.read(4))[0]
u64=lambda:struct.unpack('<Q',f.read(8))[0]
readstr=lambda:f.read(u64()).decode()
width={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def skip(t,n=1):
 if t in width:f.seek(width[t]*n,1)
 elif t==8:
  for i in range(n):f.seek(u64(),1)
 elif t==9:
  for i in range(n):skip(u32(),u64())
 else:raise ValueError(t)
align=32
for _ in range(nk):
 k,t=readstr(),u32()
 if k=='general.alignment':align=u32()
 else:skip(t)
routers=[]
for _ in range(nt):
 k=readstr(); shape=[u64() for j in range(u32())]; t=u32(); off=u64()
 if k.endswith(('ffn_gate_inp.weight','ffn_gate_inp_shexp.weight')):routers.append((k,shape,t,off))
base=(f.tell()+align-1)//align*align
print(nt,len(routers),base)
for k,shape,t,off in routers:
 if t!=0:print(k,shape,t);continue
 a=np.memmap(p,mode='r',dtype='<f4',offset=base+off,shape=tuple(shape[::-1]));ab=np.abs(a);nz=ab[ab>0];
 print(k,shape,t,'min/max',nz.min(),nz.max(),'non-BF16',np.count_nonzero(a.view('uint32')&65535),'non-f16',np.count_nonzero(a.astype('float16').astype('float32')!=a),'non-shifted',np.count_nonzero((a*16384).astype('float16').astype('float32')!=a*16384))
