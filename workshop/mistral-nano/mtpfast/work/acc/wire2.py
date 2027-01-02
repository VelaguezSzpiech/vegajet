from head import *
torch.set_num_threads(16); H=Head(); m=H.m
print('params',sum(p.numel() for p in H.parameters())/1e6,'M  clamp',H.clamp,flush=True)
nw=tt(m.w('norm.weight'))
with torch.no_grad():
    x=texts(); n,h,t=next(x); st={}; a=[]; b=H(tt(m.c.rows('tok_embeddings.weight',t[:6])),torch.cat([torch.zeros(1,3072),tt(h[:5])])).numpy()
    for i in range(6): a.append(m.mtp_step(t[i],h[i-1] if i else np.zeros(3072,F),st)[0])
    print('same as reference: max diff',np.abs(np.array(a)-b).max(),flush=True)
    for n,h,t in texts():
        h=tt(h); tr=top(h); e=tt(m.c.rows('tok_embeddings.weight',t)); z=torch.cat([torch.zeros(1,3072),h[:-1]]); t=torch.tensor(t)
        for v,hh,k in (('ours',z,{}),('state before norm',z/nw,{}),('swapped inputs',z,dict(swap=1)),('shortcut after attn',z,dict(short='r')),('no state shift',h,{})):
            g=top(H(e,hh,**k)); print(f'{n:6s} {v:20s} same as model {(g[1:]==tr[1:]).float().mean():.3f}  next word {(g[1:-1]==t[2:]).float().mean():.3f} (model {(tr[1:-1]==t[2:]).float().mean():.3f})',flush=True)
