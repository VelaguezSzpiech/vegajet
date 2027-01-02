import ctypes as C,sys,torch
sys.path.insert(0,'/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w11_dfly2')
import dfly2_ref as ref
torch.set_num_threads(2)
lib=C.CDLL('./draft.so')
lib.test_draft.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_bool]
lib.test_draft.restype=C.c_bool
h=ref.Head()
def expert(k,q2):
 w=h.raw(k+'.weight'); s=h.raw(k+'.scale'); y=torch.empty(w.shape[0],w.shape[1]*2)
 assert s.numel()*32==y.numel()
 assert lib.test_draft(w.data_ptr(),s.data_ptr(),y.numel(),y.data_ptr(),q2)
 return y
for i in range(3):
 k=f'layers.{i}.ffn.experts.{i}.w{i+1}'
 a=expert(k,False)
 assert torch.equal(a,h.fp4(k))
 b=expert(k,True)
 print('MEASURED',k,a.shape,'exact fp4, Q2 relative MSE',float((a-b).square().sum()/a.square().sum()),flush=True)
if len(sys.argv)>1:
 torch.manual_seed(23)
 d=ref.DFly2(h)
 ctx=[(torch.randn(1,640,512),torch.arange(640)[None,:]>=100) for _ in range(3)]
 pos=torch.tensor([540]); args=(torch.randn(1,5120),torch.randn(5120),torch.randn(1,5120),ctx,pos)
 prev=torch.randn(1,6,5120)
 def run():
  H=d.backbone(*args)
  return d.correct(H,prev,ctx[-1],pos)
 a=run()
 d.expert=lambda k:expert(k,False)
 b=run()
 assert torch.equal(a,b)
 d.expert=lambda k:expert(k,True)
 c=run()
 print('MEASURED synthetic corrected B6 exact FP4, Q2 cosine',torch.nn.functional.cosine_similarity(a,c,dim=-1))
