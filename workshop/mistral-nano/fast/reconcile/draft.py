import sys,itertools,json,math,tempfile
from pathlib import Path
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
import fast_drafts as f
import numpy as np, torch
from torch.nn.functional import linear
from types import SimpleNamespace
from unittest.mock import patch
torch.set_num_threads(1);torch.manual_seed(77); rng=np.random.default_rng(77)
# Metadata and two normalization vectors only; no backbone, expert or draft weights run.
g=f.GgufCheckpoint(str(next(Path(f.MODEL).glob('*.gguf'))));g.check()
print('moe params', {k:g.params['moe'][k] for k in ['num_experts','num_experts_per_tok','router_bias_space','routed_scale']})
for i,j in [(3,5),(12,21),(21,38),(22,39),(32,57)]:
 key=f'layers.{j}.attention_norm.weight';assert g.map[key][0]==f'blk.{i}.attn_norm.weight'
 if i in (3,21):
  w=g.f32(key); print('mixer gain',i,'min/max/RMS',w.min(),w.max(),np.mean(w*w)**.5)
for name,n in [('eagle3_v10_crown',26),('model',81)]:
 d=json.load(open('../'+name+'.json'));d.pop('__metadata__');assert len(d)==n
 if n==81:
  for i in range(1,5):
   for k,v in d.items():
    if k.startswith('layers.0.'):assert d[k.replace('layers.0.',f'layers.{i}.')]['shape']==v['shape']
 print(name,n,'tensors')
def unit(x,eps=1e-5):return x/torch.sqrt(torch.mean(x*x,-1,True)+eps)
# Intercept actual fusion on first call before attention. Isolate both early tap scales.
e=f.Eagle.__new__(f.Eagle);e.eps=1e-5;e.w={'mtp_fc_3tap.weight':torch.eye(3).repeat(1,3)}
class Done(Exception):pass
def front(h,ids):
 assert torch.equal(ids,torch.arange(1,257));print('fusion actual',h[0].tolist(),'expected',ref[0].tolist()); assert torch.allclose(h,ref);raise Done
e.front=front
taps=torch.ones(6,257,3);taps[0]*=2;taps[2]*=4;taps[5]*=3
ref=taps[5,:-1]+sum(unit(taps[i,:-1]) for i in [0,2,5])
try:e.predict(torch.arange(258),taps)
except Done:pass
else:raise AssertionError
# Independent per-token, per-expert MoE reference, including routing bias flipping a choice.
R=torch.randn;e.clamp=16.;e.scale=3.16;e.experts={i:(R(5,3),R(3,5)) for i in range(12)}
e.w=w={'shared_experts.w1.weight':R(5,4),'shared_experts.w2.weight':R(4,5),'gate.weight':R(12,4),'router_biases':R(12),'routed_expert_down_proj.weight':R(3,4),'routed_expert_up_proj.weight':R(4,3),'routed_expert_norm.weight':R(3)}
sc,ff=R(5,4),R(5,4)
def act(x):return torch.clamp(16*torch.tanh(x/16),min=0)**2
for space in ['score','logit']:
 e.bias_space=space;expect=[]
 for x,y in zip(sc,ff):
  a=w['gate.weight']@x;p=torch.sigmoid(a);ids=torch.argsort((p if space=='score' else a)+w['router_biases'],descending=True)[:10];z=w['routed_expert_down_proj.weight']@x
  mixed=sum(p[i]*(e.experts[int(i)][1]@act(e.experts[int(i)][0]@z)) for i in ids)*e.scale/p[ids].sum()
  expect.append(w['shared_experts.w2.weight']@act(w['shared_experts.w1.weight']@y)+w['routed_expert_up_proj.weight']@(unit(mixed)*w['routed_expert_norm.weight']))
 torch.testing.assert_close(e.moe(sc,ff),torch.stack(expect),atol=2e-5,rtol=2e-5)
print('PASS MoE both bias spaces')
x=R(3,16,48);dyn=R(3,16,2,3);base=R(2,48);out=f.convolve(x,dyn,base);ref=torch.empty_like(out)
for b,t,c in itertools.product(range(3),range(16),range(48)):
 ref[b,t,c]=sum(x[b,t-u,c]*(base[u,c]+dyn[b,t,u,c//16]) for u in range(min(t+1,2)))
torch.testing.assert_close(out,ref)
x=R(2,3,2,128);p=torch.tensor([[0,1,2],[253,254,255]]);r=f.rope(x,p);freq=1/np.power(1e4,np.arange(64)/64);c=x.numpy()[...,:64]+1j*x.numpy()[...,64:];z=c*np.exp(1j*p.numpy()[:,:,None,None]*freq);np.testing.assert_allclose(r.numpy(),np.concatenate([z.real,z.imag],-1),atol=5e-5)
print('PASS dynamic grouped block conv and complex RoPE')
for _ in range(50):
 y=rng.integers(10,size=256);path=rng.integers(10,size=(255,15));exp=[]
 for i in range(255):
  n=min(255-i,int(rng.integers(16)));path[i,:n]=y[i+1:i+1+n];exp.append(next((j for j,(a,b) in enumerate(zip(path[i],y[i+1:])) if a!=b),min(255-i,15)))
 assert f.lengths(path,y).tolist()==exp
 u=rng.normal(size=(4,3));v=rng.normal(size=(4,3,3));ch=np.arange(12).reshape(4,3);truth=ch[np.arange(4),rng.integers(3,size=4)].tolist();rank=[]
 for n in range(1,5):
  for path in itertools.product(range(3),repeat=n):
   prob=1
   for j,k in enumerate(path):
    q=np.exp(u[j]+v[j,path[j-1] if j else 0]);prob*=q[k]/sum(q)
   rank.append((-prob,[ch[j,k] for j,k in enumerate(path)]))
 expected=[i for i,(_,a) in enumerate(sorted(rank)[:29],2) if a==truth[:len(a)]]
 assert f.tree_hits(u,ch,v,999,truth)==expected
 assert not f.tree_hits(u,ch,v,999,[-1]+truth[1:])
print('PASS 50 chain trials, 50 exhaustive tree rankings incl wrong-first negatives')
f.D=4
with tempfile.TemporaryDirectory(dir='.') as folder:
 b=Path(folder)/'8192-case';rec=np.zeros((255,24));rec[:,0]=np.arange(8195,8450);rec[:,1]=np.arange(3,258);rec[:,-1]=rec[:,1]+1;rec[:,2:-1:3]=rec[:,-1,None];rec[:,4:-1:3]=1
 with b.with_suffix('.taps').open('wb') as fp:
  for i in range(0,258,32):
   ids=np.arange(i,min(258,i+32),dtype='<i4');fp.write(len(ids).to_bytes(4,'little'));ids.tofile(fp);np.ones((6,len(ids),4),dtype='<f4').tofile(fp)
 def read(a):np.savetxt(b.with_suffix('.mtp'),a);return f.read_trace(b)
 seq,_,_=read(rec);assert seq.tolist()==list(range(259))
 for col,val in [(0,33),(1,99),(-1,76),(3,np.nan)]:
  a=rec.copy();a[50,col]=val
  try:read(a)
  except ValueError:pass
  else:raise AssertionError
 print('PASS valid trace, rejected wrong position/anchor/next and NaN')
 for col,val in [(2,4.9),(5,-1),(8,262144),(4,-1)]:
  a=rec.copy();a[0,col]=val
  try:read(a)
  except ValueError:pass
  else:raise AssertionError
 print('PASS reject fraction, negative, oversized token and negative latency')
