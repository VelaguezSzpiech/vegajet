"""Inputs, small weights and expected results for dbench/draft.cpp. usage: dump.py OUT FILE.cap ANCHORS"""
import sys,runpy,struct,numpy as np,torch
from pathlib import Path
out=Path(sys.argv[1]); out.mkdir(exist_ok=True); capf=sys.argv[2]; N=int(sys.argv[3])
R='/srv/dev/projects/ds41-iq1m/draft/'; sys.argv=['score_q.py','k3']       # no files: only installs the roundings
runpy.run_path(R+'score_q.py',run_name='__main__')
sys.argv=['score.py','dspark']; g=runpy.run_path(R+'score.py',run_name='lib'); import dspark_ref as ref
n,p,d=g['cap'](capf); a=torch.arange(p,n-5); a=a[torch.linspace(0,len(a)-1,N).long()]
rec={}; bf=ref.Drafter.block_forward; mo=ref.Drafter.moe
def moe(self,b,x):
    y,i=mo(self,b,x); rec[f'ffnx{b}']=x.clone(); rec[f'ffny{b}']=y.clone(); rec[f'route{b}']=i.int().clone(); return y,i
def fwd(self,emb,p0):
    rec['emb']=emb.clone(); at=self.attention
    def att(b,x,q):
        y=at(b,x,q); rec[f'attx{b}']=x.clone(); rec[f'atty{b}']=y.clone(); return y
    self.attention=att; r=bf(self,emb,p0); rec['x']=r[0].clone(); rec['DS']=self; return r
ref.Drafter.moe=moe; ref.Drafter.block_forward=fwd
hit=g['dspark'](n,p,d,a); DS=rec.pop('DS')
def w(name,t): t=t.detach().contiguous().numpy(); t.astype(np.int32 if t.dtype.kind=='i' else np.float32).tofile(out/(name+'.bin'))
for k,v in rec.items(): w(k,v)
w('anchor',a.int()); w('hit',hit.int()); w('ids',d['ids'].int())
for b in range(3):
    w(f'ring{b}',torch.stack([DS.ring[b][i] for i in range(n)])); A=f'mtp.{b}.attn.'; F=f'mtp.{b}.ffn.'
    for k in ('wq_a.weight','wkv.weight','q_norm.weight','kv_norm.weight','attn_sink'): w(f'{b}.{k}',DS.W(A+k).float())
    for k in ('gate.weight','gate.bias'): w(f'{b}.{k}',DS.W(F+k).float())
    for k in ('attn_norm.weight','ffn_norm.weight','hc_attn_fn','hc_attn_scale','hc_attn_base','hc_ffn_fn','hc_ffn_scale','hc_ffn_base'): w(f'{b}.{k}',DS.W(f'mtp.{b}.{k}').float())
    x=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')).get(A+'wo_a.weight').float().reshape(-1,32)   # VJ_Q4_DOT8
    s=(x.abs().amax(1)/7).half(); f=s.float()[:,None]; q=torch.where(f>0,(x/f).round().clamp(-7,7),torch.zeros_like(x)).to(torch.int8).numpy().astype(np.uint8)&15
    ((q[:,::2]|(q[:,1::2]<<4)).tobytes() and (q[:,::2]|(q[:,1::2]<<4)).tofile(out/f'{b}.wo_a.q4')); s.numpy().tofile(out/f'{b}.wo_a.s')
if N<=16:
    W8=torch.float32; T=5; A_=len(a); pos=(a[:,None]+torch.arange(T)).flatten(); fc=DS.fc[pos]; a4,a8=sys.draft_a4,sys.draft_a8
    for b in range(3):
        x=rec[f'attx{b}']; A=f'mtp.{b}.attn.'; ws=DS.W
        qr=ref.rms(x@ws(A+'wq_a.weight').T,ws(A+'q_norm.weight'),DS.eps); q=(a4(qr)@ws(A+'wq_b.weight').T).view(-1,64,512); w(f'qr{b}',qr)
        q=torch.cat([q[...,:-64],ref.rope(q[...,-64:],fc)],-1); w(f'q{b}',q)
        kv=ref.rms(x@ws(A+'wkv.weight').T,ws(A+'kv_norm.weight'),DS.eps); kv=ref.fp8_round(torch.cat([kv[:,:-64],ref.rope(kv[:,-64:],fc)],-1)); w(f'kv{b}',kv)
        o=[]
        for i,c in enumerate(a.tolist()):
            k=torch.cat([torch.stack([DS.ring[b][j] for j in range(max(0,c-128),c)]),kv[i*T:i*T+T]]); s=torch.einsum('thd,kd->thk',q[i*T:i*T+T],k)*512**-.5
            pr=torch.cat([s,ws(A+'attn_sink').view(1,64,1).expand(T,64,1)],-1).softmax(-1)[...,:-1]; o.append(torch.einsum('thk,kd->thd',pr,k))
        o=torch.cat(o); o=torch.cat([o[...,:-64],ref.rope(o[...,-64:],fc,inverse=True)],-1); w(f'oraw{b}',o); o=ref.fp8_round(o.reshape(len(x),8,-1)); w(f'o{b}',o)
        oa=torch.einsum('tgd,grd->tgr',a8(o),ws(A+'wo_a.weight').view(8,-1,4096)).flatten(1); w(f'oa{b}',oa); y=a4(oa)@ws(A+'wo_b.weight').T; print('self',b,((y-rec[f'atty{b}']).norm()/y.norm()).item())
else: # spread of the CPU reference itself: the same drafts with inputs changed by 1e-6
    x0=rec['x'].clone(); E0=rec['emb']; e=E0*(1+1e-6*torch.randn_like(E0)); x1=bf(DS,e,0)[0]; w('x_noise',x1); print('CPU spread',((x1-x0).norm(dim=1)/x0.norm(dim=1)).quantile(torch.tensor([.5,.9,1.])).tolist())
print('anchors',a.tolist(),'n',n,{k:tuple(v.shape) for k,v in rec.items()})
