# Fine-tune blk.40 (experts, router and the shared output matrix stay frozen) to predict the model's own next token.
# Depth 1 from the true hidden state; depth 2 and 3 from the head's own output, as in speculative decode (their attention sees depth-1 rows).
import os,random
from head import *
EPOCHS=int(sys.argv[1]); LR=float(sys.argv[2]); OUT=sys.argv[3]; torch.set_num_threads(int(os.environ.get('TH','8'))); random.seed(0)
S='/srv/ai/work/m5n-scratch/'; H=Head(); H.m.cache_left=0
X=torch.from_numpy(np.memmap(S+'mtp_experts.f32',F,'c',shape=(512,2,4096*768)))
probe=H.m.expert(pre,3,'w1'); assert probe.shape==(4096,768) or probe.shape==(768,4096),probe.shape
s1,s2=H.m.expert(pre,3,'w1').shape,H.m.expert(pre,3,'w2').shape
H.expert=lambda e:(X[e,0].view(*s1),X[e,1].view(*s2))
W=torch.from_numpy(np.memmap(S+'W.f32',F,'c',shape=(262144,3072)))
D=json.load(open('data.json')); tr=[k for k in D if int(k[1:3])<23]; va=[k for k in D if int(k[1:3])>=23]
if os.environ.get('N'): tr=tr[:int(os.environ['N'])]; va=va[:8]
def load(k):
    ids,pl=D[k]; h=tt(np.fromfile(S+f'fin/{k}.f32',F).reshape(-1,3072)[:len(ids)]); n=min(len(h),len(ids)); n=min(n,ids.index(2,pl)+1) if 2 in ids[pl:] else n; ids=ids[:n]
    return torch.tensor(ids),torch.cat([torch.zeros(1,3072),h[:n-1]]),tt(H.m.c.rows('tok_embeddings.weight',ids)),pl
def run(k,depths=3):
    t,h,e,pl=load(k); out=[]
    for d in range(depths):            # row i: input token t[i], predicts t[i+1]
        o=H(e[d:] if d else e,h); h=o[:-1]; at=torch.arange(d,len(t)-1); at=at[at>=pl-1+d]
        out.append((o[at-d],t[at+1]))
    return out
def evaluate():
    n=[0]*3; c=[0]*3; tot=0; chain=0
    with torch.no_grad():
        for k in va:
            r=[(o@W.T).argmax(1)==y for o,y in run(k)]
            m=min(map(len,r)); ok=torch.stack([r[0][:m],r[1][:m],r[2][:m]])
            chain+=ok.int().cumprod(0).sum().item(); tot+=m
            for d in range(3):
                g=ok[:d].all(0) if d else torch.ones(m,dtype=bool); n[d]+=g.sum().item(); c[d]+=(ok[d]&g).sum().item()
    return ' '.join('%.3f'%(a/max(1,b)) for a,b in zip(c,n))+f'  tokens/step {1+chain/tot:.3f}'
P=[p for p in H.parameters()]; opt=torch.optim.AdamW(P,lr=LR,weight_decay=0,betas=(.9,.99)); t0=time.time()
print(len(tr),'train',len(va),'held out; right at depth 1 2 3:',evaluate(),f'{time.time()-t0:.0f}s',flush=True)
steps=EPOCHS*len(tr)//4; it=0
for ep in range(EPOCHS):
    random.shuffle(tr); L=[]
    for b in range(0,len(tr)-3,4):
        for g in opt.param_groups: g['lr']=LR*min(1,(it+1)/8)*max(.05,1-it/steps)
        for k in tr[b:b+4]:
            loss=sum(w*torch.nn.functional.cross_entropy(o@W.T,y) for w,(o,y) in zip((1,.6,.36),run(k))); (loss/4).backward(); L.append(loss.item())
        torch.nn.utils.clip_grad_norm_(P,1.0); opt.step(); opt.zero_grad(); it+=1
        if it%5==0: print(f'step {it}/{steps} loss {sum(L[-20:])/len(L[-20:]):.3f} {time.time()-t0:.0f}s',flush=True)
    print('epoch',ep+1,evaluate(),f'{time.time()-t0:.0f}s',flush=True); torch.save({k:v.detach() for k,v in H.p.items()},OUT)
