# Reference of the draft step with the Q8_0 weights of the plain products (k_b/v_b, head out_proj, vectors: BF16). Same inputs as the BF16 cases.
import sys, os, json, struct, mmap, numpy as np
S='/srv/dev/projects/hy41-flash/draft/src/tools'; sys.path.insert(0,S)
import hy41_draft_inputs as I
R=I.R; Q='/srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors'
f=open(Q,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); h.pop('__metadata__',None); m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
P='model.dfly_layers.'; q={k[len(P):]:v for k,v in h.items() if v['dtype']=='U8'}; old=R.Draft.__getitem__; used=set()
def get(self,k):
    if k not in q or 'kv_b_proj' in k: return old(self,k)
    used.add(k); r,c=q[k]['shape']; a=np.frombuffer(m,np.uint8,r*c,8+n+q[k]['data_offsets'][0]).reshape(-1,34)
    s=a[:,:2].copy().view('<f2').astype(np.float32); return (a[:,2:].view(np.int8).astype(np.float32)*s).reshape(r,c//34*32)
# q8_ref.py q8|bf16 CASE.dfin OUT.dfref   (bf16: must reproduce the reference that belongs to the case)
if sys.argv[1]=='q8': R.Draft.__getitem__=get
f=open(sys.argv[2],'rb'); assert f.read(8)==b'DFIN1\0\0\0'
H=struct.unpack('<9I',f.read(36)); pos,bonus,_,cap=H[:4]; D=I.D
head=np.frombuffer(f.read(D*4),np.float32); f.read(7*64*4); f.read(H[8]*4)
c=np.frombuffer(f.read(5*cap*I.KV*2),np.float16).reshape(5,cap//I.POOL,I.KV,I.POOL).transpose(0,1,3,2).reshape(5,cap,I.KV)[:,:pos].astype(np.float32)
hist=[np.concatenate([x[:,:512],x[:,512::2],x[:,513::2]],1) for x in c]
R.layer_attention=I.layer_attention_f16
r=R.draft_step(R.Draft(),R.Target(),bonus,head,pos,hist); t=[int(x) for x in r['tokens']]
I.write_ref(sys.argv[3],t,[float(x) for x in r['conf']],np.asarray(r['hd'],np.float32).reshape(-1))
print(sys.argv[1],'pos',pos,'bonus',bonus,'tokens',t,'conf',[round(float(x),5) for x in r['conf']],'Q8 tensors used',len(used),'of',len(q)-5)
