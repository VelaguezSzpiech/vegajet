#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""@one4: compare vj_hy41_rmi_{in4,val}_k3x (4 rows, one read of weights) with the pair kernels k4 on the simulator.
Real Q8 weights, layers 0 and 2, cards 0..2; bits equal and us. Run through sim.sh."""
import os,sys,struct,glob,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'/srv/dev/projects/irongate/sim'); sys.path.insert(0,'/srv/dev-bulk/builds/hy41/draft2/w8/tools')
import card,isa,gguf_slice
R=Path('/srv/dev-bulk/builds/hy41'); MOD=Path('/srv/dev-bulk/builds/hy41/draft2/eng33/tmp/vj_hy41_rmi.hsaco')
print(card.version(),MOD,file=sys.stderr)
code=isa.Code(str(MOD))
# ---- q_a+kv_a (in4)
weights={}; fmt='<Q6I10Q'
for line in (R/'draft2/trips/dump.txt').read_text().splitlines():
 p=line.split()
 if p[0]=='LAUNCH' and p[4].startswith('q_a+kv_a'): weights[int(p[1]),int(p[2])]=struct.unpack(fmt,bytes.fromhex(p[8]))
model=glob.glob(os.environ['HY_GGUF_DIR']+'/*00001*.gguf')[0]; h=gguf_slice.parse_gguf_header(model); tensors={t.name:t for t in h.tensors}
for l in (0,2):
 for i,name in enumerate(['attn_q_a','attn_kv_a_mqa','indexer.attn_k'][:weights[0,l][1]]):
  t=tensors[f'blk.{l}.{name}.weight']; rows=[1024,576,128][i]; assert t.ggml_type==8 and list(t.dims)==[3072,rows,1,1]
  with open(model,'rb') as f:
   f.seek(h.data_offset+t.offset); a=np.fromfile(f,'u1',rows*3264).reshape(rows//64,64,48,2,34).transpose(0,2,1,3,4)
  y=np.empty((rows//64,48,4352),'u1'); y[:,:,:256]=a[:,:,:,:,:2].reshape(rows//64,48,256); y[:,:,256:]=a[:,:,:,:,2:].reshape(rows//64,48,64,4,16).transpose(0,1,3,2,4).reshape(rows//64,48,4096); np.save(Path('/tmp/opencode')/f'one3-{l}-{i}.npy',y.ravel())
 t=tensors[f'blk.{l}.attn_q_a_norm.weight']; assert t.ggml_type==0
 with open(model,'rb') as f:
  f.seek(h.data_offset+t.offset); np.save(Path('/tmp/opencode')/f'one3-{l}-d.npy',np.fromfile(f,'u1',4096))
in_allocs=[]; in_cases={}
for line in (R/'split9/krow/e3.txt').read_text().splitlines():
 p=line.split(); l=int(p[2])
 if p[0]=='MEM': in_allocs.append((l,l+int(p[3]))); continue
 if not p[4].startswith('q_a+kv_a'): continue
 a=list(struct.unpack(fmt+'6I',bytes.fromhex(p[8]))); n=a[1]
 if l not in (0,2): continue
 in_cases[l]=a
print('in cases',sorted(in_cases),file=sys.stderr)
def in_mem(l,c,seed):
 a=in_cases[l].copy(); w=weights[c,l]; n=a[1]
 for i in [0,15,16,*range(7,7+n),*range(11,11+n)]: a[i]+=w[i]-weights[0,l][i]
 x=np.random.default_rng(l+42*3+seed).standard_normal(4*3072,dtype='f4')*.05
 mem=[(a[0],x.view('u1')),(a[15],np.load(Path('/tmp/opencode')/f'one3-{l}-d.npy'))]; outs=[]
 for i in range(n): mem.append((a[7+i],np.load(Path('/tmp/opencode')/f'one3-{l}-{i}.npy')))
 for i in [16,*range(11,11+n)]:
  y=np.full(4*a[i+2 if i==16 else i+8]*16,np.nan,'f4'); outs.append(y); mem.append((a[i],y.view('u1')))
 return a,mem,outs
# ---- values
vweights={}
for line in (R/'draft2/trips/dump.txt').read_text().splitlines():
 p=line.split()
 if p[0]=='LAUNCH' and p[4]=='values': vweights[int(p[1]),int(p[2])]=struct.unpack('<4Q2I',bytes.fromhex(p[8]))
v_allocs=[]; v_cases={}
for line in (R/'split9/krow/e3.txt').read_text().splitlines():
 p=line.split(); l=int(p[2])
 if p[0]=='MEM': v_allocs.append((l,l+int(p[3]))); continue
 if p[4]!='values': continue
 if l not in (0,2): continue
 v_cases[l]=list(struct.unpack('<4Q6I',bytes.fromhex(p[8])))
print('val cases',sorted(v_cases),file=sys.stderr)
def val_mem(l,c,seed):
 a=v_cases[l].copy(); w=vweights[c,l]; n=a[4]=w[4]
 for i in range(4): a[i]+=w[i]-vweights[0,l][i]
 with np.load(R/f'astra2/base/{c}-{l}-2.npz') as z:
  def get(i,size):
   start=max(int(x) for x in z.files if int(x)<=w[i]); pos=w[i]-start; t=z[str(start)][pos:pos+size]; assert t.size==size; return t
  mem=[(a[1],get(1,n*32*4352))]
  for i,step,size in [(0,45056,n*2048),(2,22528,n*1024)]:
   row=get(i,size).view('f4'); assert np.isfinite(row).all() and row.any(); x=np.zeros((4,step//4),'f4')
   for j in range(4): x[j,:len(row)]=np.roll(row,13*j+seed)
   mem.append((a[i],x.view('u1').ravel()))
 y=np.zeros((4,5632),'f4'); y[:,:n*256]=np.nan; mem.append((a[3],y.view('u1').ravel()))
 return a,mem,y
def run(code,name,args,grid,block,mem,threads=2):
 return card.launch(code,name,args,grid,block,mem,dry=False,threads=threads,par={'dram':520.})
bad=0; tin=[]; tval=[]
for l in (0,2):
 for c in range(3):
  for seed in range(1):
   a,mem,outs=in_mem(l,c,seed)
   r0=run(code,'vj_hy41_rmi_in4_k3',struct.pack(fmt+'6I',*a),(a[3]*1024,2,1),(1024,1,1),mem)
   h0=hashlib.sha256(b''.join(y.tobytes() for y in outs)).hexdigest(); outs_old=[y.copy() for y in outs]
   a,mem,outs=in_mem(l,c,seed)
   r1=run(code,'vj_hy41_rmi_in4_k3x',struct.pack(fmt+'6I',*a),(a[3]*1024,2,1),(1024,1,1),mem)
   h1=hashlib.sha256(b''.join(y.tobytes() for y in outs)).hexdigest(); outs_new=[y.copy() for y in outs]
   ok=h0==h1 and all(np.isfinite(y).all() and y.any() for y in outs); bad+=not ok
   if not ok:
    for j,(o0,o1) in enumerate(zip(outs_old,outs_new)):
     fin=np.isfinite(o0)&np.isfinite(o1); d=np.abs(o0[fin]-o1[fin]); eq=(o0.view('u4')==o1.view('u4'))
     print('   in out',j,'shape',o0.shape,'finite_diff',int(np.count_nonzero(d)),'max',float(d.max()) if d.size else 0,'bits_neq',int((~eq).sum()),'nan0',int(np.isnan(o0).sum()),'nan1',int(np.isnan(o1).sum()),flush=True)
   print(f'in  L{l} c{c} k4 {r0["us"]:8.2f} one4 {r1["us"]:8.2f} us  bits {"EQUAL" if ok else "DIFFER"}',flush=True); tin.append((l,r0['us'],r1['us']))
   a,mem,y=val_mem(l,c,seed)
   r0=run(code,'vj_hy41_rmi_val_k3',struct.pack('<4Q6I',*a),(4*a[4]*512,2,1),(512,1,1),mem)
   h0=hashlib.sha256(y.tobytes()).hexdigest()
   a,mem,y=val_mem(l,c,seed)
   r1=run(code,'vj_hy41_rmi_val_k3x',struct.pack('<4Q6I',*a),(4*a[4]*512,2,1),(512,1,1),mem)
   h1=hashlib.sha256(y.tobytes()).hexdigest()
   ok=h0==h1 and np.isfinite(y).all() and y.any(); bad+=not ok
   print(f'val L{l} c{c} k4 {r0["us"]:8.2f} one4 {r1["us"]:8.2f} us  bits {"EQUAL" if ok else "DIFFER"}',flush=True); tval.append((l,r0['us'],r1['us']))
def score(rows):
 # weighted over 12 sparse layers (l=0 type) and 30 window (l=2 type), per pass, max card roughly mean here
 sp=np.mean([o-n for l,o,n in rows if l==0])*12; win=np.mean([o-n for l,o,n in rows if l==2])*30
 return sp+win, sp, win
print('IN  saved us a pass (12 sparse + 30 window, mean card): %.1f = %.1f + %.1f'%score(tin))
print('VAL saved us a pass (12 sparse + 30 window, mean card): %.1f = %.1f + %.1f'%score(tval))
print('TOTAL saved us a pass (k=4): %.1f'% (score(tin)[0]+score(tval)[0]))
print('bad',bad); sys.exit(1 if bad else 0)
