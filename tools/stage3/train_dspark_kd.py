"""One five-slot DSpark window per update. CPU FP32 fold/STE; FP16 projection GEMMs."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from merge_dspark import Source, selected, verify, v, require
from stablekl_scale_kd import stablekl_logits_kl


class Stream(torch.autograd.Function):
    """Keep frozen routed weights off device even while the graph is live."""
    @staticmethod
    def forward(ctx, x, cpu_weight):
        ctx.w = cpu_weight
        return F.linear(x, cpu_weight.to(x.device))

    @staticmethod
    def backward(ctx, dy):
        return dy @ ctx.w.to(dy.device), None


def linear(x, w):
    return F.linear(x.half(), w.half()).float()


def rope(x, pos, c):
    r = c.qk_rope_head_dim
    freq = c.rope_theta ** (-torch.arange(0,r,2,device=x.device).float()/r)
    angle = pos[:,None]*freq
    if x.ndim==3:
        angle = angle[:,None]
    a,b = x[..., -r:].unflatten(-1,(-1,2)).unbind(-1)
    co,si = angle.cos(),angle.sin()
    return torch.cat((x[...,:-r], torch.stack((a*co-b*si,b*co+a*si),-1).flatten(-2)),-1)


class DSpark(nn.Module):
    def __init__(self, base, keep, rank=16, device='cpu', folded=False):
        super().__init__()
        self.src = src = Source(base)
        self.c, self.dev = src.c, torch.device(device)
        self.policy = v.Policy(rank=rank, alpha=rank)
        keys = selected(self.policy)
        verify(src,self.policy)
        require(len(keep)==3, 'three expert lists required')
        self.keep = keep
        for i,ids in enumerate(keep):
            require(len(ids)==len(set(ids))==44 and all(type(e)==int and 0<=e<self.c.dspark_n_routed_experts for e in ids), 'need 44 distinct source IDs per stage')
            for e in ids:
                for j in (1,2,3):
                    for suffix in ('weight','scale'):
                        k = f'mtp.{i}.ffn.experts.{e}.w{j}.{suffix}'
                        require(k in src.index,k)
        self.base = {k:src.weight(k).float() for k in keys}
        self.ad = None if folded else v.Adapters(self.policy,keys,self.base,'cpu')
        self.fixed = {}
        for k in src.index:
            if k=='head.weight' or (k.startswith(('mtp.0.','mtp.1.','mtp.2.')) and '.experts.' not in k
                                    and not k.endswith(('.scale','embed.weight')) and k not in keys):
                w = src.weight(k)
                dtype = torch.float32 if ('hc_' in k or 'gate.' in k or 'sink' in k) else torch.float16
                self.fixed[k] = w.to(device=self.dev,dtype=dtype)
        self.embed = src.weight('embed.weight')
        self.markov = src.weight('mtp.2.markov_head.embed.weight')

    def save(self,path):
        meta = dict(self.policy.metadata(), keep=json.dumps(self.keep), scope='dspark-44E')
        save_file({k:v.finite(t) for k,t in self.ad.export().items()},path,metadata=meta)

    def weight(self,k):
        if k in self.fixed:
            return self.fixed[k]
        w = self.base[k]
        dtype = torch.float32 if w.ndim==1 else torch.float16
        if self.ad is None:
            return w.to(device=self.dev,dtype=dtype)
        parts = []
        for row in range(0,len(w),512):
            sl = slice(row,row+512)
            factors = {j:self.ad.params[self.ad.tag(k,j)][slice(None) if j=='A' else sl]
                       for j in self.ad.selected[k]}
            z = v.fold(w[sl],self.policy.alpha,**factors)
            z = v.ste_fp8_block32(z) if w.ndim==2 and 'confidence_head' not in k else v.ste_bf16(z)
            parts.append(z.to(dtype))
        return torch.cat(parts).to(self.dev)

    def norm(self,x,name):
        return x * torch.rsqrt(x.square().mean(-1,True)+self.c.rms_norm_eps)*self.weight(name+'.weight')

    def mixes(self,x,p):
        c = self.c
        h,e = c.hc_mult,c.hc_eps
        y = x.flatten(1)
        z = F.linear(y,self.fixed[p+'fn'])*torch.rsqrt(y.square().mean(-1,True)+c.rms_norm_eps)
        sizes = [h,h,h*h]
        z = torch.cat([a*b for a,b in zip(z.split(sizes,-1),self.fixed[p+'scale'])],-1)
        pre,post,m = (z+self.fixed[p+'base']).split(sizes,-1)
        m = m.view(-1,h,h).softmax(-1)+e
        for j in range(c.hc_sinkhorn_iters):
            if j:
                m = m/(m.sum(-1,True)+e)
            m = m/(m.sum(-2,True)+e)
        return pre.sigmoid()+e, 2*post.sigmoid(), torch.bmm(m.transpose(1,2),x)

    def attention(self,x,main,p):
        c = self.c
        def proj(a,n):
            return linear(a,self.weight(p+n+'.weight'))
        q = proj(self.norm(proj(x,'wq_a'),p+'q_norm'),'wq_b').view(5,c.num_attention_heads,c.head_dim)
        kv = self.norm(proj(torch.cat((main,x)),'wkv'),p+'kv_norm')
        # Pure window RoPE: common position offset cancels.
        pos = torch.arange(len(kv),device=x.device)
        q,kv = rope(q,pos[-5:],c),rope(kv,pos,c)
        score = linear(q,kv)*c.head_dim**-.5
        sink = self.fixed[p+'attn_sink'][None,:,None].expand(5,-1,1)
        prob = torch.cat((score,sink),-1).softmax(-1)[...,:-1]
        o = rope(linear(prob,kv.T),-pos[-5:],c).reshape(5,c.o_groups,-1)
        w = self.fixed[p+'wo_a.weight'].view(c.o_groups,c.o_lora_rank,-1)
        o = torch.bmm(o.transpose(0,1).half(),w.transpose(1,2)).transpose(0,1)
        return proj(o.flatten(1),'wo_b')

    @lru_cache(maxsize=48)
    def expert_weight(self,k):
        q,s = self.src.raw(k+'.weight'),self.src.raw(k+'.scale')
        require(q.dtype==torch.int8 and s.dtype==v.UE and q.ndim==2 and s.shape==(len(q),q.size(1)//16)
                and q.size(1)%16==0 and not (s.view(torch.uint8)==255).any(), k+' invalid FP4')
        lut = torch.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6])
        idx = torch.stack((q&15,(q>>4)&15),-1).reshape(len(q),-1,32)
        scale = torch.exp2(s.view(torch.uint8).float()-127)
        return v.finite((lut[idx.long()]*scale[...,None]).flatten(1).half())

    def moe(self,x,i,p):
        ids = self.keep[i]
        score = F.softplus(F.linear(x,self.fixed[p+'gate.weight'][ids])).sqrt()
        top = (score+self.fixed[p+'gate.bias'][ids]).topk(3,-1).indices
        weights = score.gather(1,top)
        weights = weights*self.c.routed_scaling_factor/(weights.sum(-1,True)+1e-20)
        def expert(z,key,shared=False,route=None):
            def mat(a,j):
                n = key+'.w'+str(j)
                if shared:
                    return linear(a,self.weight(n+'.weight'))
                return Stream.apply(a.half(),self.expert_weight(n)).float()
            gate = mat(z,1).clamp_max(10)
            mid = F.silu(gate)*mat(z,3).clamp(-10,10)
            return mat(mid if shared else mid*route,2)
        out = expert(x,p+'shared_experts',True)
        for j in top.unique().tolist():
            row,col = (top==j).nonzero(as_tuple=True)
            y = expert(x[row],p+'experts.'+str(ids[j]),route=weights[row,col,None])
            out = out.index_add(0,row,y)
        return out

    def forward(self,h_L37_39,seed_id):
        c = self.c
        require(h_L37_39.ndim==3 and h_L37_39.shape[1:]==(3,c.hidden_size) and len(h_L37_39)>0,'expected [window,3,D]')
        require(0<=seed_id<c.vocab_size,'invalid seed')
        h = h_L37_39[-c.sliding_window:].flatten(1).to(self.dev).float()
        main = self.norm(linear(h,self.weight('mtp.0.main_proj.weight')),'mtp.0.main_norm')
        x = self.embed[[seed_id]+[c.dspark_noise_token_id]*4].float().to(self.dev)
        x = x[:,None].expand(-1,c.hc_mult,-1)
        pre = x.new_zeros(5,c.hc_mult)
        pre[:,0] = 1
        for i in range(3):
            p = f'mtp.{i}.'
            for sub in ('attn','ffn'):
                nxt,post,res = self.mixes(x,p+'hc_'+sub+'_')
                z = self.norm((x*pre[...,None]).sum(1),p+sub+'_norm')
                y = self.attention(z,main,p+'attn.') if sub=='attn' else self.moe(z,i,p+'ffn.')
                x,pre = res+post[...,None]*y[:,None],nxt
        x = (x*pre[...,None]).sum(1)
        logits = linear(self.norm(x,'mtp.2.norm'),self.fixed['head.weight'])
        token,rows,emb = seed_id,[],[]
        for row in logits:
            m = self.markov[token].float().to(self.dev)
            emb.append(m)
            rows.append(row+linear(m,self.fixed['mtp.2.markov_head.head.weight']))
            token = int(rows[-1].detach().argmax())
        conf = linear(torch.cat((x,torch.stack(emb)),1),self.weight('mtp.2.confidence_head.proj.weight'))
        return torch.stack(rows),conf.flatten()


def objective(model,record):
    s,conf = model(record['h_L37_39'],record['seed_id'].item())
    t = record['target_logits'].to(s.device).float()
    require(t.shape==s.shape and torch.isfinite(t).all().item(),'need five finite aligned rows')
    kl = stablekl_logits_kl(s,t,chunk_size=1,reduction='none')
    tv = .5*(s.softmax(-1)-t.softmax(-1)).abs().sum(-1)
    y = t.argmax(-1,keepdim=True)
    other = s.scatter(1,y,-torch.inf).amax(-1)
    margin = (0.25+other-s.gather(1,y).flatten()).relu()
    hit = (s.argmax(-1)==y.flatten()).float()
    calibration = F.binary_cross_entropy_with_logits(conf,hit,reduction='none')
    terms = kl+.3*tv+.1*margin+.02*calibration
    # Optional on-policy replay: teacher row j is valid only while all
    # previously emitted student IDs match the captured verification branch.
    if 'prefix_ids' in record:
        prefix = record['prefix_ids'].to(s.device)
        require(prefix.shape==(5,) and prefix.dtype==torch.long and prefix[0].item()==record['seed_id'].item(),
                'prefix_ids must be int64 [seed, draft1, draft2, draft3, draft4]')
        valid = torch.cat((prefix.new_ones(1), (prefix[1:]==s[:-1].argmax(-1)).long())).cumprod(0)
        loss = (terms*valid).sum()/valid.sum()
    else:
        loss = terms.mean()
    metrics = torch.stack((kl,hit,1-tv)).detach()
    return loss,metrics


def update(model,record,opt):
    opt.zero_grad(set_to_none=True)
    loss,metrics = objective(model,record)
    v.finite(loss).backward()
    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base','keep','captures','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--rank',choices=(16,32),type=int,default=16)
    p.add_argument('--steps',type=int,default=30)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    a = p.parse_args()
    files = sorted(a.captures.glob('*.safetensors'))
    require(files and a.steps>0 and a.lr>0,'empty capture directory or invalid training schedule')
    torch.default_generator.manual_seed(41)
    if a.device!='cpu':
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,10*(1<<30)/total),0)
    model = DSpark(a.base,json.loads(a.keep.read_text()),a.rank,a.device)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0)
    for step in range(a.steps):
        record = load_file(files[step%len(files)],device='cpu')
        metrics = update(model,record,opt)
        print(json.dumps(dict(step=step,kl=metrics[0].tolist(),hit=metrics[1].tolist(),overlap=metrics[2].tolist())),flush=True)
    model.save(a.out)
    if a.device!='cpu':
        print('peak reserved bytes',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    main()
