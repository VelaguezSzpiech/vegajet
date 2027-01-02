# SPDX-License-Identifier: AGPL-3.0-only
"""Verifier split-first: all local results and both outgoing cell arrays."""
import os,sys,struct,json,hashlib,glob
from pathlib import Path
import numpy as np
import hy41_down_sim,card,isa,gguf_slice
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; v=sys.argv[1]; base=v=='wbase'; B=D/'wbase'
layer=int(os.getenv('FO_LAYER',1));suffix=f'-{layer}';ref=B/f'results{suffix}.json'
db={'version':card.version(),'cases':{}} if base else json.loads(ref.read_text());assert db['version']==card.version();print(card.version(),v,file=sys.stderr)
weights={};regions={};fmt='<3Q6I';end='<IIQQ6I4H'
for line in (R/'draft2/trips/dump.txt').read_text().splitlines():
 p=line.split();c,l=map(int,p[1:3])
 if p[0]=='MEM':regions.setdefault(c,[]).append((l,l+int(p[3])))
 elif p[3]=='vj_hy41_split_first2':weights[c,l]=bytes.fromhex(p[8])
if base:
 model=glob.glob(os.environ['HY_GGUF_DIR']+'/*00001*.gguf')[0];h=gguf_slice.parse_gguf_header(model); tensors={t.name:t for t in h.tensors}
 def load(name,r):
  t=tensors[f'blk.{layer}.{name}.weight'];assert list(t.dims)==[3072,r,1,1]
  with open(model,'rb') as f:
   f.seek(h.data_offset+t.offset)
   if t.ggml_type==0:
    x=np.fromfile(f,'u2',r*6144).reshape(r,6144);assert not x[:,::2].any();return x[:,1::2].copy().view('u1')
   assert t.ggml_type==8
   a=np.fromfile(f,'u1',r*3264).reshape(r,96,34);return np.concatenate((a[:,:,2:].reshape(r,3072),a[:,:,:2].reshape(r,192)),axis=1)
 router=load('ffn_gate_inp',512);u=load('ffn_routed_down',1536);gu=np.stack([load('ffn_'+x+'_shexp',1536) for x in ('gate','up')],axis=1)
 for c in range(3):
  for i,t in enumerate((router[c*168:(c+1)*168 if c<2 else 512],u[c*520:(c+1)*520],gu[c*512:(c+1)*512])):np.save(B/f'{c}-{i}{suffix}',t.ravel())
 del router,u,gu,t

def score():return max(sum(db['cases'][f'{c}-{k}'][0]*41*w for k,w in ((2,16),(3,14),(4,31)))/75 for c in range(3))
if not base:before=score()
for k in (2,3,4):
 n=2 if k==2 else 4
 if not base and n!=int(v[1]):continue
 name=f'vj_hy41_split_first2_walk{n}';code=isa.Code(str((R/'split9/engg/mod' if base else D/v)/(name+'.hsaco')))
 alloc=[];cases={}
 for line in (R/f'split9/krow/e{k}.txt').read_text().splitlines():
  p=line.split();l=int(p[2])
  if p[0]=='MEM':alloc.append((l,l+int(p[3])));continue
  if p[3]!=name:continue
  a=bytes.fromhex(p[8]);z=struct.unpack_from(end,a,192);assert z[4:10]==(k,12288,2048,6144,8192,58240) and tuple(map(int,p[5:8]))==(240,1,192)
  for i in range(3):
   w,x,y,r,*_=struct.unpack_from(fmt,a,i*48);assert r==[168,520,512][i]
   for ptr,size in [(w,r*[6144,3264,6528][i]),(x,k*12288),(y,(k-1)*z[6+i]+4*r)]:assert any(lo<=ptr and ptr+size<=hi for lo,hi in alloc),(i,l,size)
  cases[l]=a
 assert len(cases)==41
 for c in range(3):
  key=f'{c}-{k}';a=bytearray(cases[layer]);z=list(struct.unpack_from(end,a,192));mem=[];outs=[];g=0;cells=0
  for i in range(3):
   seg=list(struct.unpack_from(fmt,weights[c,layer],i*48));s0=struct.unpack_from(fmt,weights[0,layer],i*48);aa=struct.unpack_from(fmt,a,i*48)
   for j in range(3):seg[j]+=aa[j]-s0[j]
   w,x,y,r=seg[:4];mat=np.load(B/f'{c}-{i}{suffix}.npy');assert mat.size==r*[6144,3264,6528][i] and any(lo<=w and w+mat.size<=hi for lo,hi in regions[c]);mem.append((w,mat))
   if i<2:g+=(r+15)//16;seg[4:7]=[g,16,0];cells+=r//8*3
   else:seg[8]=seg[4];seg[4:7]=[240,*divmod(r,240-g)]
   struct.pack_into(fmt,a,i*48,*seg)
   out=np.zeros((k,z[6+i]//4),'f4');out[:,:r]=np.nan;outs.append(out);mem.append((y,out.view('u1').ravel()))
  xdata=np.random.default_rng(42*k+c).standard_normal(k*3072,dtype='f4')*.05;mem.append((x,xdata.view('u1')))
  for j in range(2):
   if c:z[2+j]=struct.unpack_from('<Q',weights[c,layer],200+j*8)[0]
   for row in range(k):
    tx=np.zeros(cells*16,'u1');outs.append(tx);mem.append((z[2+j]+row*z[9],tx))
  struct.pack_into(end,a,192,*z);assert c or a==cases[layer]
  mem.sort(key=lambda t:t[0]);assert all(i+x.size<=j for (i,x),(j,_) in zip(mem,mem[1:]))
  b=card.launch(code,name,bytes(a),(240*192,1,1),(192,1,1),mem,dry=False,threads=2,par={'dram':520.})
  assert not card.soft.last[0] and all(np.isfinite(y).all() and y.any() for y in outs)
  assert all(np.array_equal(outs[3+i],outs[3+k+i]) and outs[3+i].reshape(-1,16).any(axis=1).all() for i in range(k))
  digest=hashlib.sha256(b''.join(y.tobytes() for y in outs)).hexdigest();assert base or db['cases'][key][1]==digest,'differ'
  db['cases'][key]=[b['us'],digest];print(key,round(b['us'],3),'equal',file=sys.stderr,flush=True)
if base:before=score()
print('weighted',before,score(),file=sys.stderr);(D/v/f'results{suffix}.json').write_text(json.dumps(db));print(f'{12275+score()-before:.3f}')
