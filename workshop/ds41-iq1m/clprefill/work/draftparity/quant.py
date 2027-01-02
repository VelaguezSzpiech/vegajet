"""Right words per place: CPU with our quantisation against original weights, every recorded place; error from whole texts (places of one text are not independent). And what a card run would have to show."""
import numpy as np
z=np.load('/srv/dev/projects/ds41-iq1m/clprose/work/cache/all16.npz')
for g in ('prose','code'):
    per=[];al=[]
    for t in sorted({k.split('/')[0] for k in z.files}):
        if not t.startswith(g): continue
        i=z[t+'/ids'];a=z[t+'/a'];w=i[a[:,None]+np.arange(1,6)]; r=lambda x:np.cumprod(x==w,1).sum(1); d=r(np.load(f'k3_{t}.npy')).astype(float)-r(z[t+'/lin_id'][:,:,0]); per.append(d.mean()); al.append(d); print(f'  {t} {d.mean():+.3f}',end='')
    d=np.concatenate(al); per=np.array(per); print(f'\n{g}: quantised - original {d.mean():+.4f} +- {d.std()/len(d)**.5:.4f} (places), +- {per.std(ddof=1)/len(per)**.5:.4f} (texts), {len(d)} places, sd per place {d.std():.2f}')
for sd in (0.76,1.09): print('places for 3 standard errors at a deviation of 0.14 / 0.10 / 0.05, sd',sd,[int(np.ceil((3*sd/x)**2)) for x in (.14,.10,.05)])
