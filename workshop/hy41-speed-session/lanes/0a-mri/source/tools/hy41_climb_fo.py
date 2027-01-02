# SPDX-License-Identifier: AGPL-3.0-only
"""Replay merged verifier FFN output with joined GGUF matrices."""
import os,sys,struct,json,hashlib,glob
from pathlib import Path
import numpy as np
import hy41_down_sim,card,isa,gguf_slice
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; v=sys.argv[1]; base=v=='fbase'; B=D/'fbase'
layer=int(os.getenv('FO_LAYER',1));assert 1<=layer<=41
suffix='' if layer==1 else f'-{layer}'
ref=B/f'results{suffix}.json'; db={'version':card.version(),'cases':{}} if base else json.loads(ref.read_text())
assert db['version']==card.version(); print(card.version(),v,file=sys.stderr)
weights={}; regions={}; fmt='<7Q14I'
for line in (R/'draft2/trips/dump.txt').read_text().splitlines():
 p=line.split();c,l=map(int,p[1:3])
 if p[0]=='MEM':regions.setdefault(c,[]).append((l,l+int(p[3])))
 elif p[3]=='vj_hy41_q8_row1_nb8' and l>0:weights[c,l]=struct.unpack_from('<3Q',bytes.fromhex(p[8]))
if base:
 model=glob.glob(os.environ['HY_GGUF_DIR']+'/*00001*.gguf')[0];h=gguf_slice.parse_gguf_header(model); tensors={t.name:t for t in h.tensors}
 def load(name):
  t=tensors[f'blk.{layer}.{name}.weight'];assert t.ggml_type==8 and list(t.dims)==[1536,3072,1,1]
  with open(model,'rb') as f:
   f.seek(h.data_offset+t.offset);return np.fromfile(f,'u1',3072*48*34).reshape(3072,48,34)
 up=load('ffn_routed_up');down=load('ffn_down_shexp')
 for c in range(3):
  a=np.concatenate((up,down[:,16*c:16*c+16]),axis=1)
  y=np.concatenate((a[:,:,2:].reshape(3072,2048),a[:,:,:2].reshape(3072,128)),axis=1)
  np.save(B/f'{c}{suffix}',y.ravel())
 del a,up,down,y
def score():return max(sum(db['cases'][f'{c}-{k}'][0]*41*w for k,w in ((2,16),(3,14),(4,31)))/75 for c in range(3))
if not base: before=score()
for k in (2,3,4):
 if not base and k!=int(v[1]):continue
 code=isa.Code(str((R/'split9/engg/mod' if base else D/v)/f'rows_k{k}.hsaco'))
 alloc=[];cases={}
 for line in (R/f'split9/krow/e{k}.txt').read_text().splitlines():
  p=line.split();l=int(p[2])
  if p[0]=='MEM':alloc.append((l,l+int(p[3])));continue
  if p[3]!=f'vj_hy41_rows_lane8_k{k}':continue
  a=list(struct.unpack(fmt,bytes.fromhex(p[8])))
  assert tuple(map(int,p[5:8]))==(48,1,512) and a[7:11]==[48,48,48,3072] and a[19:]==[1,2048] and a[13]==0
  assert a[0]==weights[0,l][0]
  for i,z in [(0,3072*2176),(3,k*12288),(6,k*8192)]:assert any(lo<=a[i] and a[i]+z<=hi for lo,hi in alloc),(i,l,z)
  for c in range(3):assert any(lo<=weights[c,l][0] and weights[c,l][0]+3072*2176<=hi for lo,hi in regions[c])
  cases[l]=a
 assert len(cases)==41
 for c in range(3):
  key=f'{c}-{k}';a=cases[layer].copy();w=weights[c,layer]
  for i in range(3):a[i*3]+=w[i]-weights[0,layer][i]
  x=np.random.default_rng(42*k+c).standard_normal(k*2048,dtype='f4')*.05;y=np.full(k*3072,np.nan,'f4')
  mem=[(a[0],np.load(B/f'{c}{suffix}.npy')),(a[3],y.view('u1')),(a[6],x.view('u1'))]
  mem.sort(key=lambda t:t[0]);assert all(i+x.size<=j for (i,x),(j,_) in zip(mem,mem[1:]))
  r=card.launch(code,f'vj_hy41_rows_lane8_k{k}',struct.pack(fmt,*a),(48*512,1,1),(512,1,1),mem,dry=False,threads=2,par={'dram':520.})
  assert not card.soft.last[0] and np.isfinite(y).all() and y.any()
  digest=hashlib.sha256(y).hexdigest();assert base or db['cases'][key][1]==digest,'differ'
  db['cases'][key]=[r['us'],digest];print(key,round(r['us'],3),'equal',file=sys.stderr,flush=True)
if base:
 before=score();raw=max(db['cases'][f'{c}-4'][0]*41 for c in range(3));print('K4 trace4 code 802.21 simulated',raw,'relative',raw/802.21-1,file=sys.stderr)
 offset=(801.17-raw)/41
 print('trace3 en offset',offset,'trace4 code held-out error',(raw+41*offset)/802.21-1,file=sys.stderr)
 assert abs((raw+41*offset)/802.21-1)<.05
print('weighted',before,score(),file=sys.stderr);(D/v/f'results{suffix}.json').write_text(json.dumps(db));print(f'{12275+score()-before:.3f}')
