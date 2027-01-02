import sys,os
os.environ['DFLY2_CPU']='1'
sys.path.insert(0,'/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w11_dfly2')
import tile_port as t, numpy as np
import torch
torch.set_num_threads(2)
h=t.Head()
seen={}
for line in open('dense-image.log'):
 if line.startswith('check'):
  _,r,k,o,s=line.split();seen[int(r),k,int(o)]=int(s)
def check(r,k,b,off=0):
 a=b.contiguous().view(torch.uint8).flatten().numpy().astype(np.uint32)
 z=int((a*np.arange(1,len(a)+1,dtype=np.uint32)).sum(dtype=np.uint32))
 expected=seen.pop((r,k,off)); print(r,k,off,z,expected,z==expected)
for r in range(3):check(r,'freq',t.inv_freq())
for k in ('2.sh2','eh'):
 x=h.get('layers.2.ffn.shared_experts.w2.weight' if k=='2.sh2' else 'mtp_fusion.eh_proj.weight')
 if k=='eh':x=torch.cat((x[:,5120:],x[:,:5120]),1)
 q=t.q8(x)
 for r in range(3):
  I=[0,640,1536,2304];H=[0,1728,3456,5120];b,s,_,_=t.tq(q,cols=I[r:r+2]) if k=='2.sh2' else t.tq(q,rows=H[r:r+2]);check(r,k,b);check(r,k+'.s',s)
for name,off in zip(('q_in','kv_in','block_gate'),(0,1280,1792)):
 x=h.get('hidden_correction.attention.'+name+'.weight')
 b=t.tq(t.q8(x))[0]
 for r in range(3):check(r,'c.rest',b,off*10240)
assert not seen
