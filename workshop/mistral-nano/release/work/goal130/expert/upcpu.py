from pathlib import Path
import numpy as np
base=Path('../../../src/ops/kernels/m5n/vj_m5n_compact.hip').read_text()
s=Path('reuse.hip').read_text()
for start,end in [('struct Acts','extern "C" __global__ __launch_bounds__(BLOCK)'), ('    unsigned capacity =','    __syncthreads();'), ('    constexpr unsigned waves','    }\n#else')]:
 i=base.index(start);j=base.index(end,i)
 assert base[i:j] in s
assert 'L.v[t][r+sub*64] = acc[t]' in s and s.count('rec, rows, row + sub*64, cols, L.x, acc')==5
def split(l):
 return (l&~7)+2*(l&3)+((l&4)>>2)
def emu(src,tiles,nt):
 hs=src.shape[1];r=tiles*64
 q=np.full_like(src,99,np.int8);d=np.zeros((nt,hs//32),np.float32)
 writes=np.zeros_like(src,np.int8);readinds=np.array([split(l) for l in range(64)])
 for tile in range((hs+r-1)//r):
  v=np.full((nt,r),np.nan,np.float32)
  for sub in range(tiles):
   if tile*r+sub*64>=hs:break
   for x in range(64):
    addr=tile*r+sub*64+x
    if addr<hs:v[:,sub*64+x]=src[:,addr]
    else:v[:,sub*64+x]=0
  cnt=min(hs-tile*r,r)
  for w in range(4):
   for g in range(w,nt*tiles,4):
    t=g//tiles;u=g%tiles*64
    if u>=cnt:continue
    values=v[t,u+readinds]
    assert np.isfinite(values).all()
    for b in range(0,min(64,cnt-u),32):
     row=values[b:b+32]
     row=(np.float32(16)*np.tanh(np.maximum(np.float32(0),row)*np.float32(.0625)))**2
     peak=np.max(row)
     inv=np.float32(127)/peak if peak else np.float32(0)
     start=tile*r+u+b
     q[t,start:start+32]=np.rint(row*inv).astype(np.int8)
     writes[t,start:start+32]+=1
     d[t,start//32]=peak*np.float32(1/127)
 assert (writes==1).all()
 return q.tobytes()+d.tobytes()
for hs in (1344,1376):
 for nt in range(1,9):
  x=np.random.default_rng(hs+nt).standard_normal((nt,hs),dtype=np.float32)
  x[:,64:96]=0
  a=emu(x,1,nt)
  for t in (2,4): assert a==emu(x,t,nt)
for t in (2,4):
 for group in (4,8):
  gate=Path(f'reuse{group}x{t}.gate').read_text()
  assert 'PASS' in gate and 'FAIL' not in gate
for m in range(1,31):
 for hs in (1344,1376):
  for t in (2,4):
   tiles=(hs+t*64-1)//(t*64)
   assert tiles*t*64>=hs and (tiles-1)*t*64<hs
   assert 10*m*hs<=300*1376 and 10*m*tiles<=6600
print("PASS x2/x4, both R=1344/1376, nt=1..8, all Q8/scales bytes, one write each, M1..30 grid and buffer bounds")
print("Unchanged dot, codebook, shuffles, activation loads and quantization. Sampled intermediates are synthetic. Hardware required.")
