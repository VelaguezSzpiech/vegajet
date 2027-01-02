import ctypes as C,sys,torch
sys.path.insert(0,'/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w11_dfly2')
import dfly2_ref as ref
torch.set_num_threads(2);torch.manual_seed(338)
run=C.CDLL('./attn.so').replay
run.argtypes=[C.c_void_p]*10+[C.c_uint,C.c_uint,C.c_void_p];run.restype=None
for pos in (1,513,1048570):
 keys=torch.randn(1,640,512); mask=torch.rand(1,640)>.2
 if pos==1:mask[:]=False
 valid=mask.int();block=torch.randn(1,6,512);angles=(pos+torch.arange(6))[:,None]*ref.inv_freq()
 cs=torch.stack([angles.cos(),angles.sin()],-1).contiguous()
 sink=torch.randn(64); rel=torch.randn(64,16);bsink=torch.randn(64);gate=torch.randn(64);bias=torch.randn(64,16)
 for slot in (0,1,2,3,4,5):
  m=1 if slot else 6
  q=torch.randn(1,m,64,512); a=angles[None,slot:slot+m,None];rot=ref.rope(q,a)
  if slot:
   v=ref.DFly2.read(rot,keys,mask,sink)
   dot=(rot[0,0]@block[0,:slot+1].T)*(512**-.5)+rel[:,:slot+1].flip(1)
   prob=torch.cat((dot,bsink[:,None]),1).softmax(-1)[:,:-1]
   v+=(prob@block[0,:slot+1])*(gate+bias[:,slot]).tanh()[:,None]
  else:v=ref.DFly2.read(rot,torch.cat([keys,block],1),torch.cat([mask,torch.ones(1,6,dtype=torch.bool)],1),sink)
  want=ref.rope(v,a,True); out=[]
  for lo,hi in [(0,24),(24,48),(48,64)]:
   x=q[:,:,lo:hi].contiguous();y=torch.empty_like(x)
   args=(x,keys,valid,block,cs,sink[lo:],rel[lo:],bsink[lo:],gate[lo:],bias[lo:])
   run(*(t.data_ptr() for t in args),slot,hi-lo,y.data_ptr());out.append(y)
  delta=(torch.cat(out,2)-want).abs().max().item(); print('MEASURED',pos,slot,delta,flush=True);assert delta<1e-5
