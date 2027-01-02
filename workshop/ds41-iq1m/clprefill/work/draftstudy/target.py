"""How undecided is our IQ1_S model itself on the 16 recorded texts, and where does the draft's word stand in its list? CPU. The recorded head input times output.weight gives its logits; checked: the best word equals the recorded one."""
import sys,struct; from pathlib import Path; import numpy as np, torch, torch.nn.functional as F
R='/srv/dev/projects/ds41-iq1m/'; sys.path.insert(0,R+'iq1s/src/tools'); from ram_t1_weights import Weights
torch.set_num_threads(8); torch.set_grad_enabled(False); W=Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s',R+'iq1s/work/cpu/decode.so')
z=np.load(R+'clprose/work/cache/all16.npz'); H={};M={}
names=[f'{k}{i}' for k in ('prose','code') for i in range(1,7)]+['prose1t','prose2t','code1t','code2t']
for n in names:
    b=(Path(R)/f'iq1s/work/caps/{n}.cap').read_bytes(); N,p=struct.unpack('<2I',b[:8]); ids=np.frombuffer(b,'i4',N,8); top=np.frombuffer(b,'i4',N,8+4*N); H[n]=torch.from_numpy(np.frombuffer(b,'f4',N*5120,8+8*N+4*N*1536).reshape(N,5120).copy()); M[n]=(N,p,ids,top)
X=torch.cat([H[n] for n in names]); L=torch.empty(len(X),129280)
for i in range(0,129280,8192): m=min(8192,129280-i); L[:,i:i+m]=F.linear(X,W.read('output.weight',i,m))
o=0; res={}
for n in names:
    N,p,ids,top=M[n]; l=L[o:o+N]; o+=N; same=(l.argmax(1).numpy()==top).mean(); a=z[n+'/a']; d=z[n+'/lin_id'][:,0]; r0=z[n+'/r0_id'][:,:2]
    P=l[a].softmax(-1); v,k=P.topk(5,-1); v=v.numpy(); k=k.numpy(); t=ids[a+1]; ent=-(P*(P+1e-12).log()).sum(-1).numpy(); dr=d[:,0]
    pd=P[torch.arange(len(a)),torch.from_numpy(dr.astype('i8'))].numpy(); rank=(P>torch.from_numpy(pd)[:,None]).sum(1).numpy()+1; top2=l[a].topk(2,-1)[0]; mar=(top2[:,0]-top2[:,1]).numpy()
    q=z[n+'/r0_val'][:,0]; res[n]=dict(same=same,p1=v[:,0],p2=v[:,1],p3=v[:,2],ent=ent,rank=rank,mar=mar,ok=dr==t,pd=pd,second=r0[:,1]==t)
np.savez('target.npz',**{f'{n}/{f}':x for n,r in res.items() for f,x in r.items()})
print('best word equals the recorded one, lowest share over the texts: %.3f'%min(r['same'] for r in res.values()))
for g,G in (('prose answers',[n for n in names if n.startswith('prose') and n[-1]!='t']),('prose thinking',['prose1t','prose2t']),('code answers',[n for n in names if n.startswith('code') and n[-1]!='t'])):
    c=lambda f:np.concatenate([res[n][f] for n in G]); ok=c('ok'); rk=c('rank'); p1=c('p1')
    print(f'\n== {g}: {len(ok)} places; first draft word right {ok.mean():.3f}')
    print(f'   draft word is the target\'s 1st/2nd/3rd/later choice: {(rk==1).mean():.3f} {(rk==2).mean():.3f} {(rk==3).mean():.3f} {(rk>3).mean():.3f}; of the misses 2nd {(rk[~ok]==2).mean():.2f}, 3rd {(rk[~ok]==3).mean():.2f}')
    print(f'   chance the target gives its best word: mean {p1.mean():.3f}, median {np.median(p1):.3f}; under 0.5 in {(p1<.5).mean():.2f}, 0.5 to 0.9 {((p1>=.5)&(p1<.9)).mean():.2f}, over 0.9 {(p1>=.9).mean():.2f}; its best two together {(p1+c("p2")).mean():.3f}; entropy {c("ent").mean():.2f} nats; margin under 0.15 logits {(c("mar")<.15).mean():.3f}')
    for lo,hi in ((0,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.01)):
        m=(p1>=lo)&(p1<hi)
        if m.any(): print(f'     target chance {lo:.1f}-{min(hi,1):.1f}: {m.mean():.2f} of places, draft right {ok[m].mean():.2f}, share of all misses {(m&~ok).sum()/(~ok).sum():.2f}')
    print(f'   draft\'s own second word right {c("second").mean():.3f}')
