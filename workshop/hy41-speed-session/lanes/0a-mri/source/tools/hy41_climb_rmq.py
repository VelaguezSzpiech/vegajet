# SPDX-License-Identifier: AGPL-3.0-only
"""Check all listed rmq grids. Replay representative window and sparse layers."""
import os,sys,struct,json,hashlib
from pathlib import Path
import numpy as np
import hy41_down_sim,card,isa
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; v=sys.argv[1]; base=v=='rbase'
ref=D/'rbase/results.json'; db={'version':card.version(),'cases':{}} if base else json.loads(ref.read_text())
assert db['version']==card.version(); print(card.version(),v,file=sys.stderr)
code=isa.Code(str((R/'split9/engg/mod' if base else D/v)/'vj_hy41_rmq.hsaco'))
weights={}
for line in (R/'draft2/trips/dump.txt').read_text().splitlines():
 p=line.split()
 if p[0]=='LAUNCH' and p[4]=='q_b+k_b+norm': weights[int(p[1]),int(p[2])]=struct.unpack('<11Q4I',bytes.fromhex(p[8]))
def score():
 return max(sum(db['cases'][f'{c}-{k}-{l}'][0]*n*w for l,n in ((0,12),(2,30)) for k,w in ((2,16),(3,14),(4,31)))/75 for c in range(3))
if not base: before=score()
for k in (2,3,4):
 if not base and k!=int(v[1]):continue
 alloc=[]; cases={}
 def groups(n):return 4*n+k+(max(0,3*n-60) if k==4 else 0)
 for line in (R/f'split9/krow/e{k}.txt').read_text().splitlines():
  p=line.split(); l=int(p[2])
  if p[0]=='MEM':alloc.append((l,l+int(p[3])));continue
  if p[3]!=f'vj_hy41_rmq_k{k}':continue
  a=list(struct.unpack('<11Q10I',bytes.fromhex(p[8]))); n=a[11]
  assert (int(p[5]),int(p[6]),int(p[7]))==(groups(n),1,512) and a[:2]==list(weights[0,l][:2])
  assert a[8:11]==[0]*3 and a[12]==200 and a[15:19]==[65,588,2200,36]
  for i,z in enumerate([n*64*4352,n*24*4352,k*4160,(k-1)*588*64+256,(k-1)*140800+n*6400,k*2304,2048,204*1152]):
   assert any(lo<=a[i] and a[i]+z<=hi for lo,hi in alloc),(i,l,z)
  cases[l]=a
 assert len(cases)==42
 for l in (0,2):
  for c in range(3):
   key=f'{c}-{k}-{l}'; a=cases[l].copy(); w=weights[c,l]; n=a[11]=w[11]; a[:2]=w[:2]
   # Project secondary rank scratch by arena displacement, not weight offsets.
   for i in range(2,8):a[i]+=w[i]-weights[0,l][i]
   with np.load(R/f'astra2/base/{c}-{l}-0.npz') as z:
    def get(i,size):
     start=max(int(x) for x in z.files if int(x)<=w[i]); pos=w[i]-start; t=z[str(start)][pos:pos+size]; assert t.size==size;return t
    mem=[(a[i],get(i,size)) for i,size in [(0,n*64*4352),(1,n*24*4352),(6,2048)]]
    for i,step,size in [(2,4160,4160),(3,588*64,256),(5,2304,2304)]:
     row=get(i,size).view('f4'); x=np.zeros((k,step//4),'f4')
     for j in range(k):x[j,:len(row)]=row*(1+j/32)
     mem.append((a[i],x.view('u1').ravel()))
   y=np.zeros((k,35200),'f4'); y[:,:n*1600]=np.nan; cache=np.zeros(204*576,'f2')
   mem.extend([(a[4],y.view('u1').ravel()),(a[7],cache.view('u1'))]); mem.sort(key=lambda t:t[0]);assert all(i+x.size<=j for (i,x),(j,_) in zip(mem,mem[1:]))
   r=card.launch(code,pname:=f'vj_hy41_rmq_k{k}',struct.pack('<11Q10I',*a),(groups(n)*512,1,1),(512,1,1),mem,dry=False,threads=2,par={'dram':520.})
   assert not card.soft.last[0] and np.isfinite(y).all() and np.isfinite(cache).all() and cache.any() and y.any()
   h=hashlib.sha256(y.tobytes()+cache.tobytes()).hexdigest();assert base or db['cases'][key][1]==h,'differ'
   db['cases'][key]=[r['us'],h];print(key,pname,round(r['us'],3),'equal',file=sys.stderr,flush=True)
if base:before=score()
print('weighted',before,score(),file=sys.stderr);(D/v/'results.json').write_text(json.dumps(db));print(f'{12275+score()-before:.3f}')
