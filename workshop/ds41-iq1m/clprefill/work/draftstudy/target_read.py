"""The table of target.py from its stored numbers (target.npz)."""
import numpy as np
z=np.load("target.npz"); res={}
for k in z.files: n,f=k.split("/"); res.setdefault(n,{})[f]=z[k]
names=list(res)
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
