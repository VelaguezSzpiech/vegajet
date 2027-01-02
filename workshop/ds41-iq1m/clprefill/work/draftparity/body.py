"""Card's draft body against the CPU, SAME input rows, same exact head on the CPU. Card rows: dspark/work/hits_* (one-card run hits-body-1). CPU original weights: accept/work/cache/*_xraw.npy. CPU with our quantisation (k3): x.bin of iq1s dumps, two texts."""
import sys,runpy,numpy as np,torch; from pathlib import Path
R='/srv/dev/projects/ds41-iq1m/'; sys.argv=['score.py','dspark']; g=runpy.run_path(R+'draft/score.py',run_name='lib'); import dspark_ref as ref
ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')); nw=ck.get('mtp.2.norm.weight'); me=ck.get('mtp.2.markov_head.embed.weight'); mh=ck.get('mtp.2.markov_head.head.weight')
rd=lambda f:torch.from_numpy(np.fromfile(f,'f4')).view(-1,5,5120); D={}; tot={}
for t,h,i in (('prose1','hits_prose1','iq1s/work/dbench/in_prose1'),('prose1t','hits_th_prose1','dspark/work/mkin_prose1t'),('code1','hits_code1','iq1s/work/dbench/in_code1'),('code1t','hits_th_code1','dspark/work/mkin_code1t')):
    n,p,d=g['cap'](R+f'iq1s/work/caps/{t}.cap'); a=torch.from_numpy(np.fromfile(R+i+'/anchor.bin','i4')).long(); raw=torch.from_numpy(np.load(R+f'accept/work/cache/{t}_xraw.npy')).float().view(-1,5,5120); ix=a-p; assert ix.max()<len(raw)
    X={'orig':raw[ix],'card_old':rd(R+f'dspark/work/{h}/x_old.bin'),'card_new':rd(R+f'dspark/work/{h}/x_new.bin')}
    if t in('prose1','code1'): X['k3']=rd(R+i+'/x.bin'); X['k3_noise']=rd(R+i+'/x_noise.bin')
    pos=a[:,None]+torch.arange(5); e=me[d['ids'][pos].flatten().long()]; H={}
    for k,x in X.items(): tk=g['head'](ref.rms(x.reshape(-1,5120),nw,1e-20),lambda i,m:e@mh[i:i+m].T).view(-1,5); H[k]=(tk==d['ids'][pos+1]).long().cumprod(1).sum(1).double(); np.save(f'body_{t}_{k}.npy',tk.numpy())
    print(t,len(a),'right words',' '.join(f'{k} {v.mean():.3f}' for k,v in H.items()))
    for u,v in (('card_new','orig'),('card_old','orig'),('k3','orig'),('card_new','k3'),('card_old','k3'),('k3_noise','k3')):
        if u in H and v in H:
            q=H[u]-H[v]; r=((X[u]-X[v]).norm(dim=2)/X[v].norm(dim=2)).median(); print(f'   {u} - {v}: {q.mean():+.3f} +- {q.std()/len(q)**.5:.3f}, better/worse {(q>0).sum()}/{(q<0).sum()}, relL2 median {r:.3f}'); tot.setdefault((u,v),{})[t]=q
print()
for grp in (('prose1','prose1t'),('code1','code1t'),('prose1','prose1t','code1','code1t')):
    for (u,v),m in tot.items():
        if all(t in m for t in grp): q=torch.cat([m[t] for t in grp]); print('+'.join(grp),u,'-',v,f'{q.mean():+.3f} +- {q.std()/len(q)**.5:.3f} at {len(q)} places')
