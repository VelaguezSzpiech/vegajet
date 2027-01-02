# SPDX-License-Identifier: AGPL-3.0-only
"""Verifier values. Apply rows_rmi to the serialized row lists, real V weights."""
import os,sys,struct,json,hashlib
from pathlib import Path
import numpy as np
import hy41_down_sim,card,isa
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; v=sys.argv[1]; base=v=='lbase'
ref=D/'lbase/results.json'; db={'version':card.version(),'cases':{}} if base else json.loads(ref.read_text())
assert db['version']==card.version(); print(card.version(),v,file=sys.stderr)
code=isa.Code(str((R/'split9/engg/mod' if base else D/v)/'vj_hy41_rmi.hsaco'))
weights={}
for line in (R/'draft2/trips/dump.txt').read_text().splitlines():
 p=line.split()
 if p[0]=='LAUNCH' and p[4]=='values': weights[int(p[1]),int(p[2])]=struct.unpack('<4Q2I',bytes.fromhex(p[8]))
def score():
 return max(sum(db['cases'][f'{c}-{k}-{l}'][0]*n*w for l,n in ((0,12),(2,30)) for k,w in ((2,16),(3,14),(4,31)))/75 for c in range(3))
if not base: before=score()
for k in (2,3,4):
 if not base and k!=int(v[1]):continue
 alloc=[]; cases={}
 for line in (R/f'split9/krow/e{k}.txt').read_text().splitlines():
  p=line.split(); l=int(p[2])
  if p[0]=='MEM':alloc.append((l,l+int(p[3])));continue
  if p[4]!='values':continue
  a=list(struct.unpack('<4Q6I',bytes.fromhex(p[8]))); n=a[4]
  assert tuple(map(int,p[5:8]))==(k,4*n,256) and a[1]==weights[0,l][1] and a[6:9]==[704,352,352]
  for i,z in enumerate([k*45056,n*32*4352,k*22528,k*22528]):
   assert any(lo<=a[i] and a[i]+z<=hi for lo,hi in alloc),(i,l,z)
  cases[l]=a
 assert len(cases)==42
 for l in (0,2):
  for c in range(3):
   key=f'{c}-{k}-{l}'; a=cases[l].copy(); w=weights[c,l]; n=a[4]=w[4]
   for i in range(4):a[i]+=w[i]-weights[0,l][i]
   with np.load(R/f'astra2/base/{c}-{l}-2.npz') as z:
    def get(i,size):
     start=max(int(x) for x in z.files if int(x)<=w[i]); pos=w[i]-start; t=z[str(start)][pos:pos+size]; assert t.size==size;return t
    mem=[(a[1],get(1,n*32*4352))]
    for i,step,size in [(0,45056,n*2048),(2,22528,n*1024)]:
     row=get(i,size).view('f4'); assert np.isfinite(row).all() and row.any(); x=np.zeros((k,step//4),'f4')
     for j in range(k):x[j,:len(row)]=np.roll(row,13*j)
     mem.append((a[i],x.view('u1').ravel()))
   y=np.zeros((k,5632),'f4'); y[:,:n*256]=np.nan
   mem.append((a[3],y.view('u1').ravel()));mem.sort(key=lambda t:t[0]);assert all(i+x.size<=j for (i,x),(j,_) in zip(mem,mem[1:]))
   r=card.launch(code,f'vj_hy41_rmi_val_k{k}',struct.pack('<4Q6I',*a),(4*n*512,(k+1)//2,1),(512,1,1),mem,dry=False,threads=2,par={'dram':520.})
   assert not card.soft.last[0] and np.isfinite(y).all() and y.any()
   h=hashlib.sha256(y).hexdigest();assert base or db['cases'][key][1]==h,'differ'
   db['cases'][key]=[r['us'],h];print(key,round(r['us'],3),'equal',file=sys.stderr,flush=True)
if base:before=score()
print('weighted',before,score(),file=sys.stderr);(D/v/'results.json').write_text(json.dumps(db));print(f'{12275+score()-before:.3f}')
