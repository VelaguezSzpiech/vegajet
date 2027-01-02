#!/usr/bin/env python3
"""CPU replay of the four adjacent attention launches. Cache the exact input state
and output digest at each boundary; equal bytes imply identical downstream inputs."""
import sys,os,struct,hashlib,json,glob
from pathlib import Path
sys.path[:0]=['/srv/dev/projects/irongate/sim','../src/tools']
import card,isa,numpy as np,gguf_slice
B=Path('/srv/dev-bulk/builds/hy41/astra2'); D=B.parent/'draft2'; E=D/'eng18/mod'; v=sys.argv[1]; dest=B/v; dest.mkdir(exist_ok=True)
model=glob.glob('/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001*.gguf')[0]
files=['vj_hy41_trips2','vj_hy41_lin_query','vj_hy41_trips','vj_hy41_q8s_attn']
cache=B/'base'; db={}; codes={}; mem={}; cases={}
for line in open(D/'trips/dump.txt'):
 p=line.split(); rank=int(p[1]); layer=int(p[2]);
 if p[0]=='MEM': mem.setdefault(rank,[]).append((layer,int(p[3])))
 elif layer in (0,2) and (p[4] in ['q_b+k_b+norm','values','out'] or p[4].startswith('attend+gate')): cases.setdefault((rank,layer),[]).append(p)
def weight(l,n,r,c,start,colslice=False):
 t=tensors[f'blk.{l}.attn_{n}.weight']; assert t.ggml_type==8
 with open(model,'rb') as f:
  f.seek(h.data_offset+t.offset+(0 if colslice else start*c//32*34)); a=np.fromfile(f,'u1',r*t.dims[0]//32*34).reshape(r,-1,34)
 if colslice:a=a[:,start//32:(start+c)//32]
 assert a.shape==(r,c//32,34)
 a=a.reshape(r//64,64,c//64,2,34).transpose(0,2,1,3,4); y=np.empty((r//64,c//64,4352),'u1');y[:,:,:256]=a[:,:,:,:,:2].reshape(r//64,c//64,256);y[:,:,256:]=a[:,:,:,:,2:].reshape(r//64,c//64,64,4,16).transpose(0,1,3,2,4).reshape(r//64,c//64,4096);return y.ravel()
def ptr(i,off):return struct.unpack_from('<Q',args[i],off)[0]
def buf(i,off):
 x=ptr(i,off); a,n=owner(x);return m[a][x-a:]
def owner(x):return next(((a,n) for a,n in mem[rank] if a<=x<a+n),None)
def init():
 rng=np.random.default_rng(rank*10+l); m={}
 for a,n in sorted(set().union(*owns)):
  y=np.zeros((n+4095)&~4095,'u1');m[a]=y
  if n<2000000:y.view('f4')[:]=rng.standard_normal(len(y)//4,dtype=np.float32)*.05
 return m
def digest(m):
 x=hashlib.sha256()
 for a in sorted(m):x.update(m[a])
 return x.hexdigest()
if v=='base':
 h=gguf_slice.parse_gguf_header(model); tensors={t.name:t for t in h.tensors}
else:
 db=json.load(open(cache/'results.json')); assert db['version']==card.version()
db['version']=card.version(); print(card.version(),file=sys.stderr)
for (rank,l),ps in sorted(cases.items()):
 assert len(ps)==4
 args=[bytes.fromhex(p[8]) for p in ps]; owns=[{owner(x) for x in struct.unpack('<%dQ'%(len(b)//8),b)}-{None} for b in args]
 if v=='base':
  m=init(); nh=struct.unpack_from('<I',args[1],56)[0]; start=rank*(11 if l==0 else 21)+(rank>0 and l==2)
  for i,off,n,r,c,s in [(0,0,'q_b',nh*256,1024,start*256),(0,8,'k_b',nh*512,192,start*512),(1,96,'gate',nh*256,3072,start*256),(2,8,'v_b',nh*256,512,start*256),(3,0,'output',3072,nh*256,start*256)]:
   w=weight(l,n,r,c,s,n=='output'); buf(i,off)[:len(w)]=w
  buf(0,16)[4096:4160].view('f4')[:]=64.;buf(1,48)[:64]=0
  kv=buf(1,8)[:128*576*2].view('f2');kv[:]=np.random.default_rng(l).normal(0,.1,len(kv))
  buf(1,16)[:nh*4]=np.fromfile(model,dtype='u1',count=nh*4,offset=h.data_offset+tensors[f'blk.{l}.attn_sinks.weight'].offset+start*4)
 for i,p in enumerate(ps):
  mod=files[i]+'.hsaco'; path=(E if v=='base' else dest)/mod; key=f'{rank}-{l}-{i}'; snap=cache/key
  if not path.exists():assert v!='base' and key in db;continue
  k=p[3]+('_t' if i in (0,2) else ''); gx,gy,b=map(int,p[5:8]);
  if mod not in codes:codes[mod]=isa.Code(str(path))
  if v=='base':
   seg={a:m[a] for a,n in sorted(owns[i])};np.savez(snap,**{str(a):x for a,x in seg.items()})
  else:
   with np.load(str(snap)+'.npz') as z:seg={int(a):z[a] for a in z.files}
  old=digest(seg);f=card.launch(codes[mod],k,args[i],(gx*b,gy,1),(b,1,1),list(seg.items()),threads=1,dry=False,par={'dram':520.}); d=digest(seg);assert old!=d
  ok=v=='base' or d==db[key][1];print(key,k,round(f['us'],3),ok,file=sys.stderr,flush=True);db[key]=[f['us'],d,ok];
  if v=='base':
   y=buf(i,[32,24,24,16][i])[:[nh*1600,nh*512,nh*256,3072][i]*4].view('f4');assert np.isfinite(y).all() and np.any(y)
scores=[sum(db[f'{r}-{l}-{i}'][0]*n for l,n in ((0,12),(2,30)) for i in range(4)) for r in range(3)];db['scores']=scores
json.dump(db,open(dest/'results.json','w'));print(scores,file=sys.stderr);print('%.3f'%max(scores));sys.exit(0 if all(db[f'{r}-{l}-{i}'][2] for r in range(3) for l in (0,2) for i in range(4)) else 1)
