"""Draft hits on captured S runs. usage: score.py dfly2|dspark FILE.cap...   S's own greedy text is the truth.
Teacher forcing equals free drafting up to the first miss, and only the run before the first miss counts."""
import sys,json,struct,time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
R='/srv/dev/projects/ds41-iq1m/'; O='/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41'
sys.path[:0]=[R+'iq1s/src/tools','/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w11_dfly2',O]
from ram_t1_weights import Weights
torch.set_num_threads(8); torch.set_grad_enabled(False)
W=Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s',R+'iq1s/work/cpu/decode.so')
def cap(f):
    b=Path(f).read_bytes(); n,np_=struct.unpack('<2I',b[:8]); o=8; d={}
    for k,t,s in (('ids','i4',(n,)),('top','i4',(n,)),('picks','i4',(n,3,512)),('h','f4',(n,5120)),('win','f4',(n,3,512)),('glob','f4',(n,512)),('taps','f4',(n,3,5120))):
        c=int(np.prod(s)); d[k]=torch.from_numpy(np.frombuffer(b,t,c,o).reshape(s).copy()); o+=4*c
    assert o==len(b),(f,o,len(b)); assert torch.equal(d['ids'][np_:],d['top'][np_-1:n-1]); return n,np_,d
emb={}
def E(ids):
    for t in set(ids.flatten().tolist())-set(emb): emb[t]=W.read('token_embd.weight',t,1)[0]
    return torch.stack([emb[t] for t in ids.flatten().tolist()]).view(*ids.shape,5120)
def head(x,bias=None): # greedy token per row, the head read in parts
    best=torch.full((len(x),),-1e30); arg=torch.zeros(len(x),dtype=torch.long)
    for i in range(0,129280,8192):
        m=min(8192,129280-i); y=F.linear(x,W.read('output.weight',i,m))
        if bias is not None: y+=bias(i,m)
        v,k=y.max(-1); s=v>best; best[s]=v[s]; arg[s]=k[s]+i
    return arg
def dfly2(n,p,d,a):
    import dfly2_ref as ref
    global D2
    if 'D2' not in globals(): D2=ref.DFly2()
    c=dict(glob=d['glob'],win={l:d['win'][:,j] for j,l in enumerate(ref.KV)},cand={l:d['picks'][:,j] for j,l in enumerate(ref.KV)})
    ctx=[D2.context(c,i,a) for i in range(3)]; mask=W.read('token_embd.weight',ref.MASK,1)[0]
    H=D2.backbone(E(d['ids'][a]),mask,d['h'][a-1],ctx,a); prev=d['ids'][a[:,None]+torch.tensor([0,0,1,2,3,4])]
    return head(D2.correct(H,E(prev),ctx[-1],a)[:,1:].flatten(0,1)).view(-1,5)
A4=getattr(sys,'draft_a4',lambda x:x) # rounded inputs, set by score_q.py
A8=getattr(sys,'draft_a8',lambda x:x)
def dspark(n,p,d,a):
    import dspark_ref as ref
    global DS
    c=json.load(open('$MNT/e/models-test/deepseek-v4.1-flash-1214/config.json')); c=c.get('text_config',c)
    if 'DS' not in globals(): DS=ref.Drafter(ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')),dict(hidden_size=5120,hc_mult=4,rms_norm_eps=1e-20,hc_eps=1e-6,hc_sinkhorn_iters=20,num_attention_heads=64,head_dim=512,qk_rope_head_dim=64,o_groups=8,sliding_window=128,dspark_num_experts_per_tok=3,routed_scaling_factor=1.5,swiglu_limit=10,rope_theta=10000))
    DS.ring=[{} for _ in range(3)]; DS.seed(0,d['taps'].flatten(1)); T=5; A=len(a); K=128
    pos=a[:,None]+torch.arange(T); near=a[:,None]-K+torch.arange(K); ok=near>=0
    def attention(b,x,_):
        w=lambda k:DS.W(f'mtp.{b}.attn.{k}'); fc=DS.fc[pos.flatten()]; x=x.view(A*T,5120)
        q=(ref.rms(x@w('wq_a.weight').T,w('q_norm.weight'),DS.eps)); q=(A4(q)@w('wq_b.weight').T).view(A*T,64,512)
        q=torch.cat([q[...,:-64],ref.rope(q[...,-64:],fc)],-1).view(A,T*64,512)
        kv=ref.rms(x@w('wkv.weight').T,w('kv_norm.weight'),DS.eps); kv=ref.fp8_round(torch.cat([kv[:,:-64],ref.rope(kv[:,-64:],fc)],-1)).view(A,T,512)
        ring=torch.stack([DS.ring[b][i] for i in range(n)]); keys=torch.cat([ring[near.clamp_min(0)],kv],1)
        s=(q@keys.transpose(1,2))*512**-.5; s=s.masked_fill(~torch.cat([ok,torch.ones(A,T,dtype=torch.bool)],1)[:,None],-torch.inf).view(A,T,64,-1)
        pr=torch.cat([s,w('attn_sink').view(1,1,64,1).expand(A,T,64,1)],-1).softmax(-1)[...,:-1]
        o=(pr.view(A,T*64,-1)@keys).view(A*T,64,512); o=torch.cat([o[...,:-64],ref.rope(o[...,-64:],fc,inverse=True)],-1)
        o=A8(ref.fp8_round(o.reshape(A*T,8,-1))); wa=w('wo_a.weight').view(8,-1,o.shape[-1])
        return A4(torch.einsum('tgd,grd->tgr',o,wa).flatten(1))@w('wo_b.weight').T
    DS.attention=attention
    ids=torch.full((A,T),c['dspark_noise_token_id']); ids[:,0]=d['ids'][a]
    x,_,_=DS.block_forward(E(ids).view(A*T,5120),0); me=DS.W('mtp.2.markov_head.embed.weight')[d['ids'][pos].flatten().long()]
    mh=DS.W('mtp.2.markov_head.head.weight')
    return head(ref.rms(x,DS.W('mtp.2.norm.weight'),DS.eps),lambda i,m:me@mh[i:i+m].T).view(A,T)
if __name__=='__main__':
    kind=sys.argv[1]; fn=dict(dfly2=dfly2,dspark=dspark)[kind]
    for f in sys.argv[2:]:
        t0=time.time(); n,p,d=cap(f); a=torch.arange(p,n-5)
        if len(a)>96: a=a[torch.linspace(0,len(a)-1,96).long()]
        g=fn(n,p,d,a); ok=(g==d['ids'][a[:,None]+torch.arange(1,6)]).long().cumprod(1)
        print('MEASURED',kind,Path(f).stem,'anchors',len(a),'tokens per step %.2f'%(1+ok.sum(1).float().mean()),'hit by slot',' '.join('%.2f'%v for v in ok.float().mean(0)),'s %.0f'%(time.time()-t0),flush=True)
