"""fit.py: small change of the DSpark draft on texts written by our IQ1_S (PLAN.md). Experts, gate, word tables and head fixed; fitted are the small vectors and a low-rank change that is added INTO the dense matrices and
rounded into the pack's own formats (4 bit in blocks of 32 for wq_b, wo_a, wo_b, shared expert; 8-bit float in blocks of 32 x 32 for main_proj, wq_a, wkv; bf16 norms). Forward always rounded, as the cards compute.
  fit.py check                     start values: experts bit for bit, matrices as in draft/score_q.py k3, gradients against small differences
  fit.py base  NAME...|all         draft words and own best words before any change (needed once per text)
  fit.py train RUN rank lr rounds part[,part] [half0|half1]   fits on these parts of texts.json, writes runs/RUN.pt every 8 updates
  fit.py align NAME...             today's draft on training texts: rows as recorded, and moved by one place
  fit.py learn RUN | choose RUN    a fit on the training texts (every 4th place) and the 4 texts for settings | on the latter only
  fit.py final BEST HALF0 HALF1    the unseen texts, once, with the three rules of PLAN.md section 3
Six threads, nice 19, processors 0-5. The work runs in a child; the parent looks at gpuq every 2 s and stands the child still while any run is on the cards, of whatever project, for its whole length."""
import os,sys,json,time,math,ctypes,subprocess,signal,struct
def on_cards(): # any job on the cards, of whatever project (order of the coordinator), that is not only waiting. Unreadable queue = as before
    try: j=json.loads(subprocess.run(['taskset','-c','0','gpuq','status'],capture_output=True,text=True,timeout=10).stdout)['jobs']
    except Exception: return None
    return any(x.get('state')!='waiting' for x in j)
def watch(): # returns in the child; the parent never returns
    pid=os.fork()
    if not pid: ctypes.CDLL(None).prctl(1,signal.SIGKILL); return # the child ends with the parent
    signal.signal(signal.SIGTERM,lambda *a:(os.kill(pid,signal.SIGCONT),os.kill(pid,signal.SIGTERM),sys.exit(143))); still=False; since=0
    while True:
        p,st=os.waitpid(pid,os.WNOHANG)
        if p: sys.exit(os.waitstatus_to_exitcode(st)&255)
        r=on_cards(); r=still if r is None else r
        if r:
            if not still: since=time.time(); print(time.strftime('%H:%M:%S'),'stands still: a run is on the cards',flush=True)
            os.kill(pid,signal.SIGSTOP) # again at every look: quiet.py may have let it go on
        elif still: os.kill(pid,signal.SIGCONT); print(time.strftime('%H:%M:%S'),'goes on after %.0f s'%(time.time()-since),flush=True)
        still=r; time.sleep(10 if still else 2) # few looks beside a measurement
if __name__=='__main__': os.environ['OMP_NUM_THREADS']='6'; os.nice(max(0,19-os.nice(0))); os.sched_setaffinity(0,set(range(6))); watch()
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
P=Path('/srv/dev/projects/ds41-iq1m'); H=Path(__file__).resolve().parent; REC=Path('/srv/dev-bulk/datasets/draft-texts/rec'); OUT=Path('/srv/dev-bulk/datasets/draft-texts/runs'); CK='$MNT/e/models-test/deepseek-v4.1-flash-1214'
sys.path[:0]=['/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41',str(P/'iq1s/src/tools')]
import dspark_ref as ref
from ram_t1_weights import Weights
torch.set_num_threads(6); D,T,K,HD,NH,RD=5120,5,128,512,64,64; EPS=1e-20; V=129280
if os.environ.get('FIT_TRY'): H2=Path(os.environ['FIT_TRY']); REC=OUT=H2 # dry run in a folder of its own: its files, its texts.json
else: H2=H
t00=time.time(); say=lambda *a:print('%6.0f s'%(time.time()-t00),*a,flush=True)
# ---- roundings; the gradient passes through as if there were none
ste=lambda x,y:x+(y-x).detach()
def b32(x,fp16,lo):
    g=x.float().reshape(-1,32); d=g.abs().amax(1,True)/7
    if fp16: d=d.half().float()
    return torch.where(d>0,(g/d).round().clamp(lo,7)*d,torch.zeros_like(g)).reshape(x.shape)
w4=lambda x:b32(x,True,-7)
def a4(x): return ste(x,b32(x.detach(),False,-8))
def a8(x):
    g=x.detach().float().reshape(-1,32); d=g.abs().amax(1,True)/127; return ste(x,torch.where(d>0,(g/d).round().clamp(-127,127)*d,torch.zeros_like(g)).reshape(x.shape))
fp8r=lambda x:x if FLOAT[0] else ste(x,ref.fp8_round(x.detach()))
def w8(x,s): return (x/s).clamp(-448,448).to(torch.float8_e4m3fn).float()*s # s: the matrix's own block scales, kept
bf=lambda x:x.to(torch.bfloat16).float()
ck=ref.Ckpt(Path(CK)); SO=Path('/dev/shm/clprefill/expert.so')
if not SO.exists(): SO.parent.mkdir(exist_ok=True); subprocess.run(['g++','-O3','-fPIC','-shared','-fopenmp','-mavx2','-mf16c',str(H/'expert.cpp'),'-o',str(SO)],check=True)
L=ctypes.CDLL(str(SO)); buf=[torch.empty(2304*5120) for _ in range(3)]; ptr=lambda a:ctypes.c_void_p(a)
def expert(k,b,raw=0):
    w,_,(r,c)=ck.raw(k); s,_,_=ck.raw(k[:-6]+'scale'); o=buf[b].view(r,c*2); L.expert(ptr(w.ctypes.data),ptr(s.ctypes.data),ctypes.c_int64(r),ctypes.c_int64(c*2),ptr(o.data_ptr()),raw); return o
FLOAT=[False] # only for the gradient check: nothing rounded that the pack rounds
cfg=json.load(open(CK+'/config.json')); cfg=cfg.get('text_config',cfg); NOISE=cfg['dspark_noise_token_id']; LIM=float(cfg['swiglu_limit']); SCALE=float(cfg['routed_scaling_factor']); PICKS=int(cfg['dspark_num_experts_per_tok']); fc_all=ref.freqs(RD,1<<16,float(cfg['rope_theta']))
class Routed(torch.autograd.Function): # the experts are read again on the way back instead of being kept: 13.6 billion numbers do not fit
    @staticmethod
    def out(b,e,x):
        q=f'mtp.{b}.ffn.experts.{e}.'; r=int(FLOAT[0]); w1,w3,w2=(expert(q+n+'.weight',i,r) for i,n in enumerate(('w1','w3','w2'))); h=F.silu((x@w1.T).clamp(max=LIM))*(x@w3.T).clamp(-LIM,LIM); return (h if r else a4(h))@w2.T
    @staticmethod
    def forward(c,x,w,idx,b):
        c.b=b; c.save_for_backward(x,w,idx); y=torch.zeros_like(x)
        for e in torch.unique(idx).tolist(): r,k=torch.where(idx==e); y.index_add_(0,r,Routed.out(b,e,x[r])*w[r,k,None])
        return y
    @staticmethod
    def backward(c,g):
        x,w,idx=c.saved_tensors; gx=torch.zeros_like(x); gw=torch.zeros_like(w)
        for e in torch.unique(idx).tolist():
            r,k=torch.where(idx==e)
            with torch.enable_grad(): z=x[r].detach().requires_grad_(); o=Routed.out(c.b,e,z)
            gw[r,k]=(o.detach()*g[r]).sum(1); gx.index_add_(0,r,torch.autograd.grad(o,z,g[r]*w[r,k,None])[0]) # the expert buffers are untouched between the two
        return gx,gw,None,None
W1=[None]
def main():
    if W1[0] is None: W1[0]=Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s',str(P/'iq1s/work/cpu/decode.so'))
    return W1[0]
emb={}
def E(ids):
    for t in set(ids.flatten().tolist())-set(emb): emb[t]=main().read('token_embd.weight',t,1)[0].clone()
    return torch.stack([emb[t] for t in ids.flatten().tolist()]).view(*ids.shape,D)
M4=['attn.wq_b','attn.wo_a','attn.wo_b','ffn.shared_experts.w1','ffn.shared_experts.w2','ffn.shared_experts.w3']; M8=['attn.wq_a','attn.wkv']
MATS=[f'mtp.{b}.{m}.weight' for b in range(3) for m in M4+M8]+['mtp.0.main_proj.weight']
VECS=[f'mtp.{b}.{v}' for b in range(3) for v in ('attn.kv_norm.weight','attn.q_norm.weight','attn_norm.weight','ffn_norm.weight','attn.attn_sink','hc_attn_base','hc_attn_fn','hc_attn_scale','hc_ffn_base','hc_ffn_fn','hc_ffn_scale')]+['mtp.0.main_norm.weight','mtp.2.norm.weight']
class Draft:
    def __init__(s,rank=0,seed=1):
        s.w0={k:ck.get(k).to(torch.bfloat16) for k in MATS}; s.sc={}; s.wq={}; s.std={}; s.lr={} # every original number of these matrices is exact in bf16 (3 bits of mantissa)
        for k in MATS:
            if s.four(k): continue
            x,_,sh=ck.raw(k[:-6]+'scale'); r,c=s.w0[k].shape; s.sc[k]=torch.from_numpy(np.exp2(np.asarray(x,np.float32).reshape(sh)-127.)).repeat_interleave(32,0).repeat_interleave(32,1)[:r,:c].to(torch.bfloat16)
        s.fix={k:ck.get(k) for b in range(3) for k in (f'mtp.{b}.ffn.gate.weight',f'mtp.{b}.ffn.gate.bias')}; s.me=ck.get('mtp.2.markov_head.embed.weight'); s.mh=ck.get('mtp.2.markov_head.head.weight')
        s.v={k:ck.get(k).clone().requires_grad_(rank>0) for k in VECS}; g=torch.Generator().manual_seed(seed)
        if rank:
            for k in MATS: # B random, A zero: the first forward is the unchanged draft; the change counts in units of the matrix's own spread
                r,c=s.w0[k].shape; s.lr[k]=(torch.zeros(r,rank,requires_grad=True),(torch.randn(rank,c,generator=g)/math.sqrt(rank)).requires_grad_()); s.std[k]=float(s.w0[k].float().std())
        s.refresh()
    @staticmethod
    def four(k): return any(m in k for m in M4)
    @torch.no_grad()
    def refresh(s): # the matrices as the cards would hold them
        for k in MATS:
            if k in s.wq and not s.lr: continue
            x=s.w0[k].float()
            if k in s.lr: A,B=s.lr[k]; x=x.addmm_(A,B,alpha=s.std[k])
            s.wq[k]=x if FLOAT[0] else w4(x) if s.four(k) else w8(x,s.sc[k].float())
    def m(s,k,x): # x @ W.T with the rounded matrix; the low-rank pair gets the gradient the matrix would get
        y=x@s.wq[k].T
        if k in s.lr and torch.is_grad_enabled(): A,B=s.lr[k]; z=s.std[k]*((x.detach()@B.T)@A.T); y=y+z-z.detach()
        return y
    def vec(s,k): v=s.v[k]; return ste(v,bf(v.detach())) if 'norm' in k and not FLOAT[0] else v
    def mix(s,x,P):
        f=x.flatten(1); r=torch.rsqrt(f.square().mean(-1,keepdim=True)+EPS); m=(f@s.vec(P+'_fn').T)*r; c,b=s.vec(P+'_scale'),s.vec(P+'_base'); e=1e-6
        pre=torch.sigmoid(m[:,:4]*c[0]+b[:4])+e; post=2*torch.sigmoid(m[:,4:8]*c[1]+b[4:8]); q=(m[:,8:]*c[2]+b[8:]).view(-1,4,4).softmax(-1)+e; q=q/(q.sum(-2,keepdim=True)+e)
        for _ in range(19): q=q/(q.sum(-1,keepdim=True)+e); q=q/(q.sum(-2,keepdim=True)+e)
        return pre,post,q
    def kv(s,b,x,fc): k=ref.rms(s.m(f'mtp.{b}.attn.wkv.weight',x),s.vec(f'mtp.{b}.attn.kv_norm.weight'),EPS); return fp8r(torch.cat([k[:,:-RD],ref.rope(k[:,-RD:],fc)],-1))
    def rings(s,taps): x=ref.rms(s.m('mtp.0.main_proj.weight',taps),s.vec('mtp.0.main_norm.weight'),EPS); fc=fc_all[:len(taps)]; return [s.kv(b,x,fc) for b in range(3)]
    def attn(s,b,x,ring,ok,fc):
        A=len(ok); w=lambda k:f'mtp.{b}.attn.{k}.weight'; q=ref.rms(s.m(w('wq_a'),x),s.vec(f'mtp.{b}.attn.q_norm.weight'),EPS); q=s.m(w('wq_b'),q if FLOAT[0] else a4(q)).view(A*T,NH,HD)
        q=torch.cat([q[...,:-RD],ref.rope(q[...,-RD:],fc)],-1).view(A,T*NH,HD); keys=torch.cat([ring,s.kv(b,x,fc).view(A,T,HD)],1)
        z=((q@keys.transpose(1,2))*HD**-.5).masked_fill(~torch.cat([ok,torch.ones(A,T,dtype=torch.bool)],1)[:,None],-torch.inf).view(A,T,NH,-1); sink=s.vec(f'mtp.{b}.attn.attn_sink').view(1,1,NH,1).expand(A,T,NH,1)
        p=torch.cat([z,sink],-1).softmax(-1)[...,:-1]; o=(p.reshape(A,T*NH,-1)@keys).view(A*T,NH,HD); o=torch.cat([o[...,:-RD],ref.rope(o[...,-RD:],fc,inverse=True)],-1); o=fp8r(o.reshape(A*T,8,-1)); o=o if FLOAT[0] else a8(o)
        k=w('wo_a'); y=torch.einsum('tgd,grd->tgr',o,s.wq[k].view(8,-1,4096))
        if k in s.lr and torch.is_grad_enabled(): a,B=s.lr[k]; u=s.std[k]*torch.einsum('tgk,grk->tgr',o.detach()@B.T,a.view(8,-1,a.shape[1])); y=y+u-u.detach()
        y=y.flatten(1); return s.m(w('wo_b'),y if FLOAT[0] else a4(y))
    def moe(s,b,x):
        q=f'mtp.{b}.ffn.'; g=F.softplus(x@s.fix[q+'gate.weight'].T).sqrt(); idx=(g+s.fix[q+'gate.bias']).topk(PICKS,dim=-1)[1]; w=g.gather(1,idx); w=w/(w.sum(-1,keepdim=True)+1e-20)*SCALE
        X=x if FLOAT[0] else a4(x); y=Routed.apply(X,w,idx,b); S=q+'shared_experts.'; h=F.silu(s.m(S+'w1.weight',X).clamp(max=LIM))*s.m(S+'w3.weight',X).clamp(-LIM,LIM); return y+s.m(S+'w2.weight',h if FLOAT[0] else a4(h))
    def places(s,t,a): return s.many([(t,a)])
    def many(s,groups): # final rows [A*5, 5120] for places of one or more texts, in one pass: the experts are decoded once. Positions count from the first row known: the turning by position only sees differences
        R=[[],[],[]]; ok=[]; fc=[]
        for t,a in groups:
            n=a[:,None]-K+torch.arange(K)-t.first; ok.append(n>=0); fc.append((a[:,None]+torch.arange(T)-t.first).flatten())
            for b,r in enumerate(s.rings(t.taps)): R[b].append(r[n.clamp_min(0)])
        R=[torch.cat(r) for r in R]; ok=torch.cat(ok); fc=fc_all[torch.cat(fc)]; ids=torch.cat([t.ids[a] for t,a in groups]); A=len(ids)
        q=torch.full((A,T),NOISE); q[:,0]=ids; h=E(q).view(A*T,D).unsqueeze(1).repeat(1,4,1); pre=torch.zeros(A*T,4); pre[:,0]=1.
        for b in range(3):
            B=f'mtp.{b}.'
            def att(h,pre,ring,b=b,B=B): p,o,c=s.mix(h,B+'hc_attn'); y=s.attn(b,ref.rms((pre.unsqueeze(-1)*h).sum(1),s.vec(B+'attn_norm.weight'),EPS),ring,ok,fc); return o.unsqueeze(-1)*y.unsqueeze(1)+(c.unsqueeze(-1)*h.unsqueeze(2)).sum(1),p
            h,p=checkpoint(att,h,pre,R[b],use_reentrant=False) if torch.is_grad_enabled() else att(h,pre,R[b])
            f,o,c=s.mix(h,B+'hc_ffn'); y=s.moe(b,ref.rms((p.unsqueeze(-1)*h).sum(1),s.vec(B+'ffn_norm.weight'),EPS)); h=o.unsqueeze(-1)*y.unsqueeze(1)+(c.unsqueeze(-1)*h.unsqueeze(2)).sum(1); pre=f
        return ref.rms((pre.unsqueeze(-1)*h).sum(1),s.vec('mtp.2.norm.weight'),EPS)
def loops(w): # the recorder's rule (Repeats in iq_draft_record.hpp) on the written words: place where a loop begins or None, and the share of 8-word pieces that stood before
    seen=set(); hit=[]; at=None
    for i in range(len(w)-7):
        k=tuple(w[i:i+8]); hit.append(k in seen); seen.add(k)
        if at is None and len(hit)>=64 and sum(hit[-64:])>16: at=len(hit)-64+hit[-64:].index(True)
    return at,sum(hit)/max(1,len(hit))
class Text:
    def __init__(s,name):
        s.name=name; f=REC/(name+'.drec'); s.top=None
        if f.exists():
            b=f.read_bytes(); assert b[:8]==b'VJDREC1\0'; r,w,s.first,n,co,top,sc,_=struct.unpack('<8I',b[8:40]); o=40; s.ids=torch.from_numpy(np.frombuffer(b,'<i4',r+w,o).astype(np.int64)); o+=4*(r+w)+16*co
            s.steps=np.frombuffer(b,np.dtype([('pos','<u4'),('keep','<u4'),('sum','<u8')]),co,o-16*co); s.taps=torch.from_numpy(np.frombuffer(b,'<f2',n*15360,o).astype(np.float32)).view(n,15360)*sc; o+=n*30720; s.p=r; z=np.frombuffer(b,np.dtype([('all','<f4'),('id','<u4',top),('v','<f4',top)]),w-1,o); assert o+516*(w-1)==len(b)
            s.top=torch.from_numpy(z['id'].astype(np.int64)),torch.from_numpy(z['v'].copy())-torch.from_numpy(z['all'].copy())[:,None]; assert torch.equal(s.top[0][:,0],s.ids[r+1:]) and s.first+n==r+w-1 # row r+i chooses word r+i+1
        else: b=(P/'iq1s/work/caps'/(name+'.cap')).read_bytes(); n,s.p=struct.unpack('<2I',b[:8]); s.first=0; s.ids=torch.from_numpy(np.frombuffer(b,'<i4',n,8).astype(np.int64)); s.taps=torch.from_numpy(np.frombuffer(b,'<f4',n*15360,len(b)-n*61440).copy()).view(n,15360)
        s.n=s.first+len(s.taps); s.all=torch.arange(s.p,min(s.n,len(s.ids)-5)) # places with five following words
        s.loop,s.repeats=loops(s.ids[s.p:].tolist())
@torch.no_grad()
def words(x,prev,mh,me,most=1): # the best `most` draft words over all 129,280, first = the draft's word
    best=[]; m=me[prev]
    for i in range(0,V,8192): n=min(8192,V-i); v,k=(F.linear(x,main().read('output.weight',i,n))+m@mh[i:i+n].T).topk(most,-1); best.append((v,k+i))
    v,k=(torch.cat([b[j] for b in best],1) for j in (0,1)); return k.gather(1,v.topk(most,-1)[1])
@torch.no_grad()
def drafts(d,t,a,most=1): # [A, 5, most]
    o=[]
    for i in range(0,len(a),240): b=a[i:i+240]; o.append(words(d.places(t,b),t.ids[b[:,None]+torch.arange(T)].flatten(),d.mh,d.me,most).view(len(b),T,-1))
    return torch.cat(o)
truth=lambda t,a:t.ids[a[:,None]+torch.arange(1,T+1)]
def per_step(g,u): return 1+(g==u).long().cumprod(1).sum(1).float().mean().item()
split=lambda *p:[o['name'] for o in json.load(open(H2/'texts.json')) if o['part'] in p]
def load(names):
    r=[]
    for n in names:
        if not (REC/(n+'.drec')).exists() and not (P/'iq1s/work/caps'/(n+'.cap')).exists(): say('NOT RECORDED',n); continue
        t=Text(n)
        if t.loop is not None or t.repeats>.10: say('REFUSED, repeats itself:',n,'%.2f of its pieces, loop from word %s on'%(t.repeats,t.loop)); continue
        r.append(t)
    return r
def base_of(t): f=OUT/'base'/(t.name+'.pt'); assert f.exists(),'first: fit.py base '+t.name; return torch.load(f)
def base_names(c): # for `fit.py base`: training texts and those for settings only; the unseen ones get theirs inside final(), after the check that nothing is missing
    ok=split('train','settings'); c=ok if c==['all'] else c
    if bad:=[n for n in c if n not in ok]: raise SystemExit('REFUSED: the score of an unseen text belongs to the final judgement: '+' '.join(bad))
    return c
def make_base(names,tell=True):
    (OUT/'base').mkdir(parents=True,exist_ok=True); d=Draft()
    for t in load(names):
        f=OUT/'base'/(t.name+'.pt')
        if not f.exists(): torch.save(drafts(d,t,t.all,24).to(torch.int32),f)
        if not tell: continue
        g=base_of(t)[...,0]; u=truth(t,t.all); say('MEASURED before',t.name,'places',len(t.all),'words a step %.3f'%per_step(g,u),'wrong %.3f'%(g!=u).float().mean().item(),'repeats %.2f'%t.repeats)
def spread(v,n=10000): v=np.asarray(v); r=np.random.default_rng(1); return np.quantile(v[r.integers(0,len(v),(n,len(v)))].mean(1),[.05,.95])
def told(what,rows):
    if not rows: return
    r=[x[1] for x in rows]; q=[100*(x[3]/x[2]-1) for x in rows]; lo,hi=spread(r); a,b=spread(q); say('MEASURED %-14s %2d texts: repaired %+.3f (%+.3f to %+.3f), words a step %.3f to %.3f, by text %+.1f %% (%+.1f to %+.1f)'%(what,len(rows),np.mean(r),lo,hi,np.mean([x[2] for x in rows]),np.mean([x[3] for x in rows]),np.mean(q),a,b))
OLD=['prose1','prose2','prose3','prose4','prose5','prose6','prose1t','prose2t','code1','code2','code3','code4','code5','code6','code1t','code2t']
PROSE=('novel','paper','answer','prose'); pick=lambda rows,*k:[x for x in rows if x[0].startswith(k)]
def parts(rows): told('prose, all',pick(rows,*PROSE)); told('  new prose',pick(rows,*PROSE[:3])); told('  novels',pick(rows,'novel')); told('  papers',pick(rows,'paper')); told('  answers',pick(rows,'answer')); told('  old prose',pick(rows,'prose')); told('code',pick(rows,'newcode','code')); told('chat',pick(rows,'chat')); told('raw, long',pick(rows,'raw'))
def unseen_ok(names,there): # names to judge; there = which of them can be read. Raises instead of judging the wrong texts
    marked=split('unseen'); every=[o['name'] for o in json.load(open(H2/'texts.json'))]; both=set(every)&set(OLD)
    if both: raise SystemExit('REFUSED: names of new and old texts are the same: '+' '.join(sorted(both)))
    if bad:=[n for n in names if n not in marked and n not in OLD]: raise SystemExit('REFUSED: not marked unseen: '+' '.join(bad))
    if len(set(names))!=len(names): raise SystemExit('REFUSED: a text twice')
    gone=[n for n in marked+OLD if not n.startswith('raw') and (n not in names or n not in there)]; novels=[n for n in gone if n.startswith('novel')]
    if novels or len(gone)>1: raise SystemExit('REFUSED: missing, record again first: '+' '.join(gone))
    return gone
def rules(best,half0,half1): # rows (name, repaired, words a step before, after); True = passed
    names=[x[0] for x in best]; assert names==[x[0] for x in half0]==[x[0] for x in half1]; r,h0,h1=(np.array([x[1] for x in pick(z,*PROSE)]) for z in (best,half0,half1)); c=np.array([100*(x[3]/x[2]-1) for x in pick(best,'newcode','code')]); lo=spread(r)[0]
    one=r.mean()>=.10 and lo>0; two=r.mean()-(h0.mean()+h1.mean())/2>0; three=c.mean()>=-1.
    say('RULE 1',len(r),'prose texts: repaired %.3f, lower end %+.3f:'%(r.mean(),lo),'PASS' if one else 'FAIL'); say('RULE 2 all training texts %.3f, halves %.3f and %.3f:'%(r.mean(),h0.mean(),h1.mean()),'PASS' if two else 'FAIL'); say('RULE 3',len(c),'code texts: words a step %+.2f %%:'%c.mean(),'PASS' if three else 'FAIL'); return bool(one and two and three)
def final(runs):
    f=OUT/'final.json'; assert len(runs)==3 and not f.exists(),'three fits, judged once'; names=split('unseen')+OLD; there=[t.name for t in load(names)]; gone=unseen_ok(names,there); say('missing:',gone or 'none'); make_base(there,tell=False); rows=[]
    for r in runs: say('==',r); rows.append(judge(restore(r),there))
    ok=rules(*rows); f.write_text(json.dumps(dict(runs=runs,missing=gone,rows=rows,passed=ok))); say('TEST','PASSED' if ok else 'NOT PASSED: stop')
def later(run): # only after a pass and rec1m.sh (PLAN.md section 14): old and new draft on the rows of 192 words at each of four places near 1,048,000 words. Told place by place; no rule, no choice
    global REC; z=json.loads((OUT/'final.json').read_text()); assert z['passed'] and run==z['runs'][0],'only the fit that passed'
    REC=REC.parent/'rec1m'; names=sorted(f.stem for f in REC.glob('*.drec')); assert names; make_base(names,tell=False); rows=judge(restore(run),names); told('novel at 1M',[x for x in rows if not x[0].startswith('p1')]); told('papers tail, 1M',pick(rows,'p1m'))
def noise(run): # beside the final numbers, no rule (PLAN.md section 11): how far do three seeds of 0.02 % noise on the rows move the mean over the 20 prose texts
    assert (OUT/'final.json').exists(),'only after the final judgement'; texts=load([n for n in split('unseen')+OLD if n.startswith(PROSE)]); clean=[t.taps for t in texts]; wrong={}
    for who in ('before','after'):
        d=Draft() if who=='before' else restore(run)
        for seed in (0,1,2,3): # 0 = the rows as recorded
            for i,t in enumerate(texts): t.taps=clean[i]*(1+2e-4*torch.randn(clean[i].shape,generator=torch.Generator().manual_seed(100*seed+i))) if seed else clean[i]; a=t.all[::3]; wrong[who,seed,i]=(drafts(d,t,a)[...,0]!=truth(t,a)).float().mean().item()
        del d
    m=[np.mean([1-wrong['after',s,i]/wrong['before',s,i] for i in range(len(texts))]) for s in range(4)]; say('MEASURED mean repaired share over',len(texts),'prose texts, every 3rd place: as recorded %.3f, with noise %s'%(m[0],' '.join('%.3f'%x for x in m[1:])))
def align(names):
    assert not set(names)&set(split('unseen')) and not set(names)&set(OLD),'not on unseen texts'; d=Draft()
    for t in load(names): # the row of place p put at p+1, and at p-1
        a=t.all[2::4]; u=truth(t,a); o=[]; x=t.taps
        for by in (0,1,-1): t.taps=x.roll(by,0); g=drafts(d,t,a)[...,0]; o+=[per_step(g,u)]
        t.taps=x; q=t.steps; q=q[(q['pos']>=t.p)&(q['pos']<=int(t.all[-1]))]; a=torch.from_numpy(q['pos'].astype(np.int64)); keep=torch.from_numpy(q['keep'].astype(np.int64))-1; u=truth(t,a); y=[]
        for by in (0,1): t.taps=x.roll(by,0); run=(drafts(d,t,a)[...,0]==u).long().cumprod(1).sum(1); y+=[(run>=keep)[keep>0].float().mean().item()] # the live draft had `keep` right words there: does today's draft find them from these rows
        t.taps=x; say('MEASURED rows of %-9s words a step as recorded %.3f, one place later %.3f, one earlier %.3f (sees the next word); of %d live steps with right draft words found again: %.3f as recorded, %.3f one place later'%(t.name,*o,int((keep>0).sum()),*y))
def live(names): # after `fit.py base`: in the live steps with right draft words, does today's draft find them from the recorded rows (base), and from rows one place later (60 of these steps)? Ends with an error if a text is off
    base_names(names); d=Draft(); off=[]
    for t in load(names):
        q=t.steps; q=q[(q['pos']>=t.p)&(q['pos']<=int(t.all[-1]))&(q['keep']>1)]; a=torch.from_numpy(q['pos'].astype(np.int64)); keep=torch.from_numpy(q['keep'].astype(np.int64))-1; found=lambda g,a,k:((g==truth(t,a)).long().cumprod(1).sum(1)>=k).float().mean().item()
        y=found(base_of(t)[a-t.p][...,0].long(),a,keep); i=torch.linspace(0,len(a)-1,min(60,len(a))).long(); x=t.taps; t.taps=x.roll(1,0); z=found(drafts(d,t,a[i])[...,0],a[i],keep[i]); t.taps=x; bad=y<.9 or z>y-.2; off+=[t.name]*bad
        say('MEASURED %-9s %3d live steps with right draft words, found again: %.3f as recorded, %.3f one place later%s'%(t.name,len(a),y,z,'  OFF' if bad else ''))
    if off: raise SystemExit('ROWS OFF: '+' '.join(off))
    say('ROWS IN PLACE')
def judge(d,names,step=1):
    rows=[]
    for t in load(names):
        a=t.all[::step]; o=base_of(t)[::step,:,0].long(); g=drafts(d,t,a)[...,0]; u=truth(t,a); w0,w1=(o!=u).float().sum().item(),(g!=u).float().sum().item(); rows.append((t.name,1-w1/w0,per_step(o,u),per_step(g,u))); say('  %-8s repaired %+.3f, words a step %.3f to %.3f'%rows[-1])
    parts(rows); return rows
def save(d,f): torch.save(dict(v={k:x.detach() for k,x in d.v.items()},lr={k:(a.detach(),b.detach()) for k,(a,b) in d.lr.items()}),f)
@torch.no_grad()
def restore(run):
    z=torch.load(OUT/(run+'.pt')); d=Draft(z['lr'][MATS[0]][0].shape[1])
    for k in d.v: d.v[k].copy_(z['v'][k])
    for k in d.lr: d.lr[k][0].copy_(z['lr'][k][0]); d.lr[k][1].copy_(z['lr'][k][1])
    d.refresh(); return d
HR=[None]
def head_rows(c): # rounded to bf16, only while fitting; judged with the exact head
    if HR[0] is None:
        HR[0]=torch.empty(V,D,dtype=torch.bfloat16)
        for i in range(0,V,8192): HR[0][i:i+8192]=main().read('output.weight',i,min(8192,V-i)).to(torch.bfloat16)
    return HR[0][c].float()
def loss_of(d,groups,near):
    x=d.many(groups); cat=lambda f:torch.cat([f(t,a[:,None]+torch.arange(T)).flatten(0,1) for t,a in groups]); prev=cat(lambda t,q:t.ids[q]); u=cat(lambda t,q:t.ids[q+1]); ti,tp=cat(lambda t,q:t.top[0][q-t.p]),cat(lambda t,q:t.top[1][q-t.p]) # chance row i belongs to position p+i and chooses the word behind it
    c=torch.unique(torch.cat([u,ti[:,:24].flatten(),near.flatten().long()])); at=torch.full((V,),-1); at[c]=torch.arange(len(c)); y=(x@head_rows(c).T+d.me[prev]@d.mh[c].T).log_softmax(-1)
    ti=at[ti]; tp=tp.exp()*(ti>=0); tp=tp/tp.sum(-1,keepdim=True); return (-.5*(tp*y.gather(1,ti.clamp_min(0))).sum(-1)-.5*y.gather(1,at[u][:,None])[:,0]).mean()
def memory(): return [int(l.split()[1])/1e6 for l in open('/proc/self/status') if l.startswith('RssAnon')][0]
def halves(texts): base=sorted({t.name.removesuffix('b') for t in texts}); return [[t for t in texts if base.index(t.name.removesuffix('b'))%2==h] for h in (0,1)] # by whole books, papers and questions
def enough(texts,parts): # before every fit, also the first: PLAN.md section 12
    w=sum(len(t.ids)-t.p for t in texts); n=[len(x) for x in halves(texts)]
    if parts!=['train']: raise SystemExit('REFUSED: fits use the part train alone')
    if w<11000 or min(n)<10: raise SystemExit('REFUSED: %d clean training words, halves of %d and %d texts; 11,000 and 10 are needed, first the coordinator'%(w,*n))
def train(run,rank,lr,rounds,parts,half=None):
    OUT.mkdir(exist_ok=True); f=OUT/(run+'.pt'); assert not f.exists(),'this run exists'; assert 'unseen' not in parts,'unseen texts are never fitted'; texts=load(split(*parts)); assert all(t.top is not None for t in texts)
    if OUT==REC.parent/'runs': enough(texts,parts)
    if half is not None: texts=halves(texts)[half]
    base={t.name:base_of(t) for t in texts}; d=Draft(rank); g=torch.Generator().manual_seed(7); lo=[p for ab in d.lr.values() for p in ab]; big=list(d.v.values()); per,four=64,4; batches=[]; k=0; past=[]
    opt=torch.optim.Adam([dict(params=[p],lr0=lr,lr=0.) for p in lo]+[dict(params=[p],lr0=lr*max(1e-3,float(p.detach().abs().mean())),lr=0.) for p in big],betas=(.9,.99)); n=max(1,int(rounds*sum(len(t.all) for t in texts)/2/(per*four)))
    h=torch.Generator().manual_seed(11); see=[(t,t.all[torch.randperm(len(t.all),generator=h)[:per]]) for t in sorted(texts,key=lambda t:t.name)[::max(1,len(texts)//8)][:8]]
    @torch.no_grad()
    def seen(): return float(np.mean([loss_of(d,see[i:i+four],torch.cat([base[t.name][a-t.p] for t,a in see[i:i+four]])).item() for i in range(0,len(see),four)])) # the same places of 8 training texts every time
    say('texts',len(texts),'places',sum(len(t.all) for t in texts),'numbers fitted',sum(p.numel() for p in lo+big),'updates',n)
    was=seen(); say('fixed places before the fit, loss %.4f'%was)
    while k<n:
        while len(batches)<four: # every round: half of the places of every text, in new random order, in groups of one text
            new=[(t,x[j:j+per]) for t in texts for x in [t.all[torch.randperm(len(t.all),generator=g)[:len(t.all)//2]]] for j in range(0,len(x)-per//2,per)]; batches+=[new[i] for i in torch.randperm(len(new),generator=g).tolist()]
        opt.zero_grad(); now,batches=batches[:four],batches[four:]; l=loss_of(d,now,torch.cat([base[t.name][a-t.p] for t,a in now])); l.backward(); s=l.item()
        torch.nn.utils.clip_grad_norm_(lo+big,1.); k+=1; w=min(1.,k/5)*(.1+.45*(1+math.cos(math.pi*(k-1)/n)))
        for x in opt.param_groups: x['lr']=x['lr0']*w
        opt.step(); d.refresh(); past.append(s); say('update %d of %d, loss %.4f, mean of the last 8 %.4f, own memory %.1f GB'%(k,n,s,np.mean(past[-8:]),memory()))
        if k%8==0 or k==n: save(d,f)
        if k in (-(-n//3),-(-2*n//3),n):
            z=seen(); say('fixed places after update %d: loss %.4f, change %+.4f'%(k,z,z-was))
            if k==-(-n//3) and z>=was: save(d,f); raise SystemExit('NOT LEARNING: the loss on the same training places did not fall after a third of the updates (order of the coordinator)')
    say('fit done',run)
def check():
    ns=dict(torch=torch,bits=3); src=(P/'draft/score_q.py').read_text(); a=src.index('def q(x)'); exec(src[a:src.index('def b32')],ns); ok=True
    for b,e in ((0,0),(1,77),(2,127)):
        for w in 'w1','w2','w3': k=f'mtp.{b}.ffn.experts.{e}.{w}.weight'; x=ck.get(k); ok&=torch.equal(expert(k,0),ns['q'](x)) and torch.equal(expert(k,0,1),x)
    d=Draft(); r=[ok,all(torch.equal(d.w0[k].float(),ck.get(k)) for k in MATS),all(torch.equal(d.wq[k],ck.get(k)) for k in MATS if not d.four(k)),all(torch.equal(d.wq[k],w4(ck.get(k))) for k in MATS if d.four(k))]
    for n,x in zip(('experts as in the 3-bit pack, bit for bit','matrices exact in bf16','8-bit matrices unchanged by their own rounding','4-bit matrices as in score_q'),r): say('PASS' if x else 'FAIL',n)
    return all(r)
def gradients(): # without the pack's rounding (it has no slope): the loss along a direction against the gradient, per group of numbers
    FLOAT[0]=True; torch.manual_seed(3); d=Draft(4); t=Text('prose1'); a=t.all[::40][:3]; good=True
    with torch.no_grad(): [A.normal_(0,.02) for A,B in d.lr.values()]
    def f(): d.refresh(); return d.places(t,a)
    x=f(); r=torch.randn_like(x); (x*r).sum().backward()
    for name,ps in [('low rank '+m,[p for k,ab in d.lr.items() if m in k for p in ab]) for m in M4+M8+['main_proj']]+[('vectors '+m,[p for k,p in d.v.items() if m in k]) for m in ('kv_norm','q_norm','attn_norm','ffn_norm','main_norm','2.norm','sink','hc_attn','hc_ffn')]:
        with torch.no_grad():
            g=[p.grad.clone() for p in ps]; rs=[]
            for size in (1e-3,3e-4,1e-4): # several sizes: too large bends, too small drowns in the 24 bits of a float
                u=[q/(q.norm()+1e-30)*p.norm().clamp_min(1e-3)*size for p,q in zip(ps,g)]; want=sum((q*w).sum().item() for q,w in zip(g,u)); v=0
                for sign in (1,-1): [p.add_(q*sign) for p,q in zip(ps,u)]; v+=sign*(f().double()*r).sum().item()/2; [p.sub_(q*sign) for p,q in zip(ps,u)]
                rs.append(v/want)
        good&=min(abs(x-1) for x in rs)<.05; say('  %-34s ratio of difference to gradient %s'%(name,' '.join('%.3f'%x for x in rs)))
    FLOAT[0]=False; say('PASS' if good else 'FAIL','gradients'); return good
if __name__=='__main__':
    c=sys.argv[1:]
    if c[0]=='check': r=check(); r=gradients() and r; sys.exit(not r)
    elif c[0]=='gradients': sys.exit(not gradients())
    elif c[0]=='base': make_base(base_names(c[1:]))
    elif c[0]=='train': train(c[1],int(c[2]),float(c[3]),float(c[4]),c[5].split(','),int(c[6][-1]) if len(c)>6 else None)
    elif c[0]=='align': align(c[1:])
    elif c[0]=='live': live([t.name for t in load(split('train','settings'))] if c[1:]==['all'] else c[1:])
    elif c[0]=='learn': d=restore(c[1]); say('== training texts'); judge(d,split('train'),4); say('== texts for settings'); judge(d,split('settings'))
    elif c[0]=='choose': judge(restore(c[1]),split('settings'))
    elif c[0]=='final': final(c[1:])
    elif c[0]=='noise': noise(c[1])
    elif c[0]=='later': later(c[1])
    elif c[0]=='sleep': say('child',os.getpid()); n=0; t=time.time(); [say('turn',i) for i in range(int(c[1])) if not time.sleep(1)] # for the test of the watcher
