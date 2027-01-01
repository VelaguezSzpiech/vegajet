import sys,inspect,textwrap,ast
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
import fast_drafts as f
from fast_drafts import torch,np,F,tree_hits
from types import SimpleNamespace
torch.set_num_threads(1);torch.manual_seed(127)
# Run exact DFlash input/position, mask and selector expressions separately, not full layers.
source=ast.parse(textwrap.dedent(inspect.getsource(f.DFlash.predict))).body[0].body
def execute(nodes):exec(compile(ast.Module(body=nodes,type_ignores=[]),'fast_drafts.py','exec'),globals())
N=2311;D=2;tokens=torch.arange(N+1);taps=torch.randn(6,N,D);norm=f.norm
w={'fc.weight':torch.randn(D,5*D),'hidden_norm.weight':torch.randn(D)}
self=SimpleNamespace(w=w,target=SimpleNamespace(embed=lambda ids:ids))
loop=next(node for node in source if isinstance(node,ast.For));execute(source[:source.index(loop)])
assert torch.equal(h[:,0],tokens[N-255:N]) and (h[:,1:]==999).all()
assert torch.equal(ctx,norm(torch.cat([taps[j] for j in (0,1,3,4,5)],1)@w['fc.weight'].T,w['hidden_norm.weight'],1e-6))
mask_nodes=[node for node in ast.walk(loop) if isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None) in ('mask','diff')]
for a in (0,16,240):
 sl=slice(a,a+16);execute(mask_nodes)
 for i in range(len(mask)):
  anchor=N-255+a+i
  for j in range(16):
   assert pos[a+i,j]==anchor+j
   actual=mask[i,j].nonzero().flatten().tolist()
   assert actual==list(range(anchor+j-2047,anchor))+list(range(N,N+j+1))
print('PASS DFlash anchor/masks and positions; 2047 included, 2048 excluded; no future target or block keys')
# Actual selector tail vs separate per-token walk with no precomputed lattice.
h=torch.randn(255,15,2);unary=torch.randn(255,15,32);choices=torch.randint(0,N,(255,15,32));choices[:,:,0]=anchors[:,None]+torch.arange(1,16);choices.clamp_max_(N+15)
w.update({'candidate_selector.hidden_projection.weight':torch.randn(5,2),'candidate_selector.predecessor_codebook':torch.randn(N+16,5),'candidate_selector.successor_codebook':torch.randn(N+16,5)})
k=next(i for i,node in enumerate(source) if isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None)=='gate');execute(source[k:-1]);changes=0
for j in range(255):
 last=int(anchors[j]);assert len(tree[j])<=min(255-j,15)
 for d in range(15):
  scores=unary[j,d]+suc[choices[j,d]]@(pre[last]*(w['candidate_selector.hidden_projection.weight']@h[j,d]))
  last=int(choices[j,d,scores.argmax()]);assert chain[j][d]==last;changes+=int(scores.argmax()!=unary[j,d].argmax())
print('PASS selector 3825 decisions; non-unary choices',changes)
# Exercise unmodified Eagle.predict with cheap deterministic front, fake projections, variable survival.
e=f.Eagle.__new__(f.Eagle);e.eps=1e-5;e.w={'mtp_fc_3tap.weight':torch.zeros(2,6),'attention.wq.weight':torch.zeros(4096,2),'attention.wo.weight':torch.zeros(2,4096),'shortcut_moe_pre_norm.weight':torch.ones(2),'ffn_norm.weight':torch.ones(2),'mtp_norm.weight':torch.ones(2)}
e.w['attention.wo.weight'][0,0]=1;e.moe=lambda sc,ff:torch.zeros_like(ff)
seq=torch.arange(260);taps=torch.randn(6,259,2);survive=torch.arange(255)%8;alive=torch.arange(255);depth=0
def front(h,ids):
 global current
 assert torch.equal(ids,seq[1:-1] if not depth else 4+alive+depth)
 if not depth:assert torch.equal(h,taps[5,:-1])
 else:torch.testing.assert_close(h,prior)
 current=ids;res=torch.zeros(len(ids),2);res[:,1]=1;return res,res,torch.zeros(len(ids),256),ids.float()[:,None].expand(-1,256)
def proj(h):
 global depth,alive,prior
 # Uniform attention over keys 1..anchor plus the current branch only.
 end=4+alive+depth;ref=torch.stack([(end+1)/2,torch.ones(len(end))],1);torch.testing.assert_close(h,f.norm(ref),rtol=1e-5,atol=1e-6)
 answer=torch.where(survive[alive]>depth,end+1,0);ok=(answer==end+1)&(end<258);prior=h[ok];alive=alive[ok];depth+=1;return None,answer[:,None]
e.front=front;e.target=SimpleNamespace(project=proj);path=e.predict(seq,taps)
assert np.array_equal(f.lengths(path,seq[-256:].numpy()),np.minimum(survive.numpy(),255-np.arange(255)))
print('PASS EAGLE distinct inputs, causal mean attention, feedback, mixed pruning, terminal boundaries')
