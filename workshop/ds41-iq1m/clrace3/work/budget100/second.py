"""second.py : one extra row for the draft's second word, at today's 1M times by width. Best case: the threshold is chosen on the same places, and the engine could check two words for one position (it cannot). ESTIMATE."""
import numpy as np
z=np.load('/srv/dev/projects/ds41-iq1m/clprose/work/cache/all16.npz'); N=[f'prose{i}' for i in range(1,7)]+['prose1t','prose2t']; E=[];S=[];M=[];S1=[];R=[]
for n in N:
    ids,a=z[n+'/ids'],z[n+'/a']; I=z[n+'/lin_id']; p=np.exp(z[n+'/lin_val']-z[n+'/lin_lse'][...,None]); t=np.stack([ids[a+1+j] for j in range(5)],1); ok=I[:,:,0]==t; pre=np.concatenate([np.ones((len(a),1),bool),np.cumprod(ok,1)[:,:4].astype(bool)],1)
    pp=np.concatenate([np.ones((len(a),1)),np.cumprod(p[:,:,0],1)[:,:4]],1); E.append(pre&(I[:,:,1]==t)); S.append(pp*p[:,:,1]); M.append(~ok[:,0]); R.append(pre&~ok)
E,S,M,R=map(np.concatenate,(E,S,M,R)); print(f'places {len(E)}; second word right by slot (words before right): {E.mean(0).round(3)}; of the first misses at that slot {(E.sum(0)/R.sum(0)).round(2)}; all slots {E.sum()/R.sum():.2f}')
C={}; 
for l in open('costs.log'):
    if 'by rows' in l: C[l.split()[0]]=(float(l.split('drafted ')[1].split()[0]),eval(l.split('by rows ')[1].split(']')[0]+']'),float(l.split(' words/step')[0].split()[-1]))
b=S.argmax(1); s=S.max(1); e=E[np.arange(len(b)),b]; o=np.argsort(-s); ce=np.cumsum(e[o])/len(e); sh=np.arange(1,len(e)+1)/len(e)
for p,(V,c,w) in C.items():
    d=(c[3]-c[1])/2; out=[]
    for nm,val in(('one word more',V),('1.5 words more',1.5*V)):
        g=ce*val-sh*d; i=int(g.argmax()); orc=E.any(1).mean()*(val-d); out.append(f'{nm}: best {max(0,g[i]):.2f} ms/step = {max(0,g[i])/w:.2f} ms/word (used in {sh[i]:.0%} of steps); with perfect knowledge {orc:.2f} ms/step')
    print(f'{p}: extra row {d:.2f} ms, needs a hit chance over {d/V:.0%};',' | '.join(out))
print('hit rate of the best 5/10/20/30/50 % of places:',[round(float(ce[int(q*len(e))-1]/q),2) for q in(.05,.1,.2,.3,.5)])
