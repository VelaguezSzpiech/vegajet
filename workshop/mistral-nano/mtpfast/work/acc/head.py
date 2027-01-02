# blk.40 (draft head) in PyTorch, exact arithmetic of m5n_oracle.mtp_step without the 8-bit rounding.
import sys,json,glob,time
import numpy as np, torch
B='/srv/dev-bulk/builds/m5n/'; sys.path.insert(0,B+'neonmtp/src/tools/m5n')
import m5n_oracle as mo
from m5n_gguf import GgufCheckpoint
F=np.float32; pre='mtp_layers.0.'
def tt(a): return torch.from_numpy(np.array(a,F))
def rms(x,w,eps): return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+eps)*w
def act(x,c): return torch.relu(c*torch.tanh(x/c))**2 if c else torch.relu(x)**2
class Head(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.m=m=mo.Model(GgufCheckpoint(glob.glob('/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf')[0]),cache_gb=8.0,taps=False)
        s.eps=m.eps; s.clamp=float(m.clamp or 0); s.p=torch.nn.ParameterDict(); s.ex={}
        names=['mtp_norm_e','mtp_norm_h','mtp_linear','mtp_norm']+[pre+n for n in ('attention_norm','ffn_norm','shortcut_moe_pre_norm','attention.wq','attention.wk','attention.wv','attention.wo','routed_expert_down_proj','routed_expert_up_proj','routed_expert_norm','shared_experts.w1','shared_experts.w2')]
        for n in names: s.p[n.replace('.','/')]=torch.nn.Parameter(tt(m.w(n+'.weight')))
        s.nh=m.p['n_heads']; s.d=m.p['head_dim']
    def w(s,n): return s.p[n.replace('.','/')]
    def expert(s,e):
        if e not in s.ex: s.ex[e]=(tt(s.m.expert(pre,e,'w1')),tt(s.m.expert(pre,e,'w2')))
        return s.ex[e]
    def route(s,short):
        i,w=s.m.route(pre,short.detach().numpy()); return torch.from_numpy(i.astype(np.int64)),tt(w)
    def forward(s,e,h,swap=0,short='x'):
        eps=s.eps; e=rms(e,s.w('mtp_norm_e'),eps); h=rms(h,s.w('mtp_norm_h'),eps)
        x=torch.cat([h,e] if swap else [e,h],1)@s.w('mtp_linear').T; T=len(x)
        a=rms(x,s.w(pre+'attention_norm'),eps); q=(a@s.w(pre+'attention.wq').T).view(T,s.nh,s.d).transpose(0,1); k=a@s.w(pre+'attention.wk').T; v=a@s.w(pre+'attention.wv').T
        o=torch.nn.functional.scaled_dot_product_attention(q,k[None].expand(s.nh,-1,-1),v[None].expand(s.nh,-1,-1),is_causal=True)
        r=x+o.transpose(0,1).reshape(T,-1)@s.w(pre+'attention.wo').T
        y=rms(r,s.w(pre+'ffn_norm'),eps); z0=rms(r if short=='r' else x,s.w(pre+'shortcut_moe_pre_norm'),eps)
        ids,wt=s.route(z0); z=z0@s.w(pre+'routed_expert_down_proj').T; acc=torch.zeros_like(z)
        for j in ids.unique().tolist():
            rows,cols=torch.nonzero(ids==j,as_tuple=True); w1,w2=s.expert(j)
            acc=acc.index_add(0,rows,wt[rows,cols][:,None]*(act(z[rows]@w1.T,s.clamp)@w2.T))
        r=r+rms(acc,s.w(pre+'routed_expert_norm'),eps)@s.w(pre+'routed_expert_up_proj').T+act(y@s.w(pre+'shared_experts.w1').T,s.clamp)@s.w(pre+'shared_experts.w2').T
        return rms(r,s.w('mtp_norm'),eps)
W=torch.from_numpy(np.fromfile(B+'final4/work/nll/W.f32',F).reshape(-1,3072))
def top(H): return torch.cat([(H[a:a+250]@W.T).argmax(1) for a in range(0,len(H),250)])
def texts():
    ids={}
    for l in open(B+'final4/work/nll.jsonl'):
        d=json.loads(l); ids[d['id']]=d['ids']
    for n in ('notes','learn','doc','code'): yield n,np.fromfile(B+f'final4/work/nll/{n}_c1.f32',F).reshape(-1,3072),ids[n+'_c1']
