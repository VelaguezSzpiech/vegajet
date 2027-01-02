"""DSpark hits with routed experts requantized. usage: score_q.py BITS FILE.cap...  BITS 2|3 = VJ_Q2/Q3_DOT8, group 64, same rule as pack_f32_to_vj_sub4; 0 = original.
k3|k2 = what the vj_dspark_v5/v6 kernels compute: as 3|2, plus VJ_Q4_DOT8 weights for wq_b, wo_a, wo_b and the shared expert, and 4-bit inputs to all of these (8-bit for wo_a)."""
import sys,re,runpy,torch,torch.nn.functional as F
from pathlib import Path
full=sys.argv[1][0]=='k'; bits=int(sys.argv[1].lstrip('k')); H=Path(__file__).resolve().parent
sys.path.insert(0,'/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41')
import dspark_ref as ref
def q(x):
    s=x.shape; g=x.float().reshape(-1,64); top=2**bits-1
    lo=g.min(1,True).values; hi=g.max(1,True).values
    d=torch.where(hi==lo,torch.ones_like(lo),(hi-lo)/top).half().float()
    d=torch.where(d==0,torch.full_like(d,2**-24),d); z=(-lo/d).half().float()
    assert torch.isfinite(z).all() and torch.isfinite(d).all()
    return ((g/d+z).clamp(0,top).round()-z).mul(d).reshape(s)
def b32(x,fp16,lo): # 32-value blocks, scale max/7, nearest even
    g=x.float().reshape(-1,32); d=g.abs().amax(1,True)/7
    if fp16: d=d.half().float()
    return torch.where(d>0,(g/d).round().clamp(lo,7)*d,torch.zeros_like(g)).reshape(x.shape)
w4=lambda x:b32(x,True,-7)
a4=lambda x:b32(x,False,-8)
def a8(x):
    g=x.float().reshape(-1,32); d=g.abs().amax(1,True)/127; return torch.where(d>0,(g/d).round().clamp(-127,127)*d,torch.zeros_like(g)).reshape(x.shape)
if bits:
    get=ref.Ckpt.get; pat=re.compile(r'^mtp\.\d\.ffn\.experts\.\d+\.w[123]\.weight$'); seen=[0]
    def g(self,k):
        x=get(self,k)
        if pat.match(k): x=q(x); seen[0]+=1
        elif full and dense.match(k): x=w4(x); nd[0]+=1
        return x
    ref.Ckpt.get=g
if full:
    dense=re.compile(r'^mtp\.\d\.(attn\.(wq_b|wo_a|wo_b)|ffn\.shared_experts\.w[123])\.weight$'); nd=[0]; sys.draft_a4=a4; sys.draft_a8=a8
    def moe(self,b,x):
        M='mtp.%d.ffn.'%b; s=F.softplus(x.float()@self.W(M+'gate.weight').T).sqrt(); idx=(s+self.W(M+'gate.bias')).topk(self.k,dim=-1)[1]
        w=s.gather(1,idx); w=w/(w.sum(-1,keepdim=True)+1e-20)*self.scale; L=self.lim; X=a4(x); y=torch.zeros(len(x),self.D)
        hid=lambda x,g,u:a4(F.silu((x@g.T).clamp(max=L))*(x@u.T).clamp(-L,L))
        for e in torch.unique(idx).tolist():
            P=M+'experts.%d.'%e; r,k=torch.where(idx==e); h=hid(X[r],self.ck.get(P+'w1.weight'),self.ck.get(P+'w3.weight'))
            y.index_add_(0,r,(<email>(P+'w2.weight').T)*w[r,k,None])
        S=M+'shared_experts.'; return y+hid(X,self.W(S+'w1.weight'),self.W(S+'w3.weight'))@self.W(S+'w2.weight').T,idx
    ref.Drafter.moe=moe
sys.argv=['score.py','dspark']+sys.argv[2:]
runpy.run_path(str(H/'score.py'),run_name='__main__')
if bits: print('requantized expert reads',seen[0],'dense',nd[0] if full else 0)
