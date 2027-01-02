# SPDX-License-Identifier: AGPL-3.0-only
"""Verifier input projections; real packed weights, replicated rank scratch offsets."""
import os,sys,struct,json,hashlib,glob
from pathlib import Path
import numpy as np
import hy41_down_sim,card,isa,gguf_slice
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; v=sys.argv[1]; base=v=='ibase'
ref=D/'ibase/results.json'; db={'version':card.version(),'cases':{}} if base else json.loads(ref.read_text())
assert db['version']==card.version(); print(card.version(),v,file=sys.stderr)
code=isa.Code(str((R/'split9/engg/mod' if base else D/v)/'vj_hy41_rmi.hsaco'))
weights={}; fmt='<Q6I10Q'
for line in (R/'draft2/trips/dump.txt').read_text().splitlines():
 p=line.split()
 if p[0]=='LAUNCH' and p[4].startswith('q_a+kv_a'):weights[int(p[1]),int(p[2])]=struct.unpack(fmt,bytes.fromhex(p[8]))
if base:
 model=glob.glob(os.environ['HY_GGUF_DIR']+'/*00001*.gguf')[0];h=gguf_slice.parse_gguf_header(model); tensors={t.name:t for t in h.tensors}
 for l in (0,2):
  for i,name in enumerate(['attn_q_a','attn_kv_a_mqa','indexer.attn_k'][:weights[0,l][1]]):
   t=tensors[f'blk.{l}.{name}.weight'];rows=[1024,576,128][i];assert t.ggml_type==8 and list(t.dims)==[3072,rows,1,1]
   with open(model,'rb') as f:
    f.seek(h.data_offset+t.offset);a=np.fromfile(f,'u1',rows*3264).reshape(rows//64,64,48,2,34).transpose(0,2,1,3,4)
   y=np.empty((rows//64,48,4352),'u1');y[:,:,:256]=a[:,:,:,:,:2].reshape(rows//64,48,256);y[:,:,256:]=a[:,:,:,:,2:].reshape(rows//64,48,64,4,16).transpose(0,1,3,2,4).reshape(rows//64,48,4096);np.save(D/f'ibase/{l}-{i}',y.ravel())
  t=tensors[f'blk.{l}.attn_q_a_norm.weight'];assert t.ggml_type==0
  with open(model,'rb') as f:
   f.seek(h.data_offset+t.offset);np.save(D/f'ibase/{l}-d',np.fromfile(f,'u1',4096))
def score():
 return max(sum(db['cases'][f'{c}-{k}-{l}'][0]*n*w for l,n in ((0,12),(2,30)) for k,w in ((2,16),(3,14),(4,31)))/75 for c in range(3))
raw=[0.,0.,0.]; window=[0.,0.,0.]
if not base: before=score()
for k in (2,3,4):
 if not base and k!=int(v[1]):continue
 alloc=[];cases={}
 for line in (R/f'split9/krow/e{k}.txt').read_text().splitlines():
  p=line.split();l=int(p[2])
  if p[0]=='MEM':alloc.append((l,l+int(p[3])));continue
  if not p[4].startswith('q_a+kv_a'):continue
  a=list(struct.unpack(fmt+'6I',bytes.fromhex(p[8]))); n=a[1]; gx=a[n+2]
  assert (n,gx) in ((2,25),(3,27)) and tuple(map(int,p[5:8]))==(k,gx,256) and a[3:5]==[16,25] and a[17:21]==[192,65,64,36]
  assert a[7:10]==list(weights[0,l][7:10]) and a[15]==weights[0,l][15]
  spans=[(0,k*12288),(15,4096),(16,k*4160)]
  for i,z in enumerate([1024,576,128][:n]):
   assert a[19+i]*16==z; spans.extend([(7+i,z*3264),(11+i,k*z*4)])
  for i,z in spans:assert any(lo<=a[i] and a[i]+z<=hi for lo,hi in alloc),(i,l,z)
  cases[l]=a
 assert len(cases)==42
 for l in (0,2):
  for c in range(3):
   key=f'{c}-{k}-{l}'; a=cases[l].copy();w=weights[c,l];n=a[1]
   for i in [0,15,16,*range(7,7+n),*range(11,11+n)]:a[i]+=w[i]-weights[0,l][i]
   x=np.random.default_rng(l+42*k).standard_normal(k*3072,dtype='f4')*.05
   mem=[(a[0],x.view('u1')),(a[15],np.load(D/f'ibase/{l}-d.npy'))];outs=[]
   for i in range(n):mem.append((a[7+i],np.load(D/f'ibase/{l}-{i}.npy')))
   for i in [16,*range(11,11+n)]:
    y=np.full(k*a[i+2 if i==16 else i+8]*16,np.nan,'f4');outs.append(y);mem.append((a[i],y.view('u1')))
   mem.sort(key=lambda t:t[0]);assert all(i+x.size<=j for (i,x),(j,_) in zip(mem,mem[1:]))
   if base and k==2:
    single=[(w[0],x[:3072].view('u1')),(w[15],np.load(D/f'ibase/{l}-d.npy')),(w[16],np.zeros(4160,'u1'))]
    for i in range(n):single.extend([(w[7+i],np.load(D/f'ibase/{l}-{i}.npy')),(w[11+i],np.zeros(a[19+i]*64,'u1'))])
    z=card.launch(code,'vj_hy41_lin_in16',struct.pack(fmt,*w),(a[n+2]*1024,1,1),(1024,1,1),single,dry=False,threads=2,par={'dram':520.})
    assert not card.soft.last[0];raw[c]+=z['us']*(12 if l==0 else 30)
    if l==2: window[c]=z['us']*30
   r=card.launch(code,f'vj_hy41_rmi_in4_k{k}',struct.pack(fmt+'6I',*a),(a[n+2]*1024,(k+1)//2,1),(1024,1,1),mem,dry=False,threads=2,par={'dram':520.})
   assert not card.soft.last[0] and all(np.isfinite(y).all() and y.any() for y in outs)
   digest=hashlib.sha256(b''.join(y.tobytes() for y in outs)).hexdigest();assert base or db['cases'][key][1]==digest,'differ'
   db['cases'][key]=[r['us'],digest];print(key,round(r['us'],3),'equal',file=sys.stderr,flush=True)
if base:
 before=score()
 print('one-row analog trace8 less stamps 460.94 vs simulated',raw,'relative',max(raw)/460.94-1,file=sys.stderr)
 # Fit a per-launch offset only on window layers. Check held-out sparse layers.
 offset=(326.48-max(window))/30
 sparse=max(x-y for x,y in zip(raw,window))+12*offset
 print('analog window offset',offset,'held-out sparse',sparse,'vs 134.46, relative',sparse/134.46-1,file=sys.stderr)
 assert abs(sparse/134.46-1)<.05
print('weighted',before,score(),file=sys.stderr);(D/v/'results.json').write_text(json.dumps(db));print(f'{12275+score()-before:.3f}')
