#!/usr/bin/env python3
"""Fixed threshold for draft2's next load, chosen on tool and de only; and the calibration of the draft model's confidences."""
import policy as p; from policy import *
T=load(); dr=DRAFT+HOST; C={2:11.,3:14.,4:17.}; G=[i/20 for i in range(6,20)]
sp=lambda x,th:(lambda r:1e3*r[0]/r[1])(play([x],thr(th),C,dr)); pair=lambda a,b:2/(1/a+1/b)
for one in (7.64,8.5):
    p.PLAIN0=one; print(f'\nC = {one} / 11 / 14 / 17 ms, draft + host {dr:.2f}\n| threshold | tool | de | both (chosen on this) |\n|---|---|---|---|')
    v={th:(sp(T['tool'],th),sp(T['de'],th)) for th in G}
    for th,(a,b) in v.items(): print(f'| {th:.2f} | {a:.1f} | {b:.1f} | {pair(a,b):.1f} |')
    b=max(G,key=lambda th:pair(*v[th])); print('CHOSEN',b)
    print('only afterwards, en and code: '+'; '.join(f'{th:.2f}: '+' / '.join(f"{sp(T[n],th):.0f}" for n in ('en','code')) for th in (.45,b)))
print('\ncalibration: draft i, given that the drafts before it are right; confidence class: places, mean confidence -> share right (MEASURED on the CPU reference)')
E_=[0,.5,.7,.8,.9,.95,.98,1.01]
for names in (list(T),['tool','de'],['en','code']):
    print('\n'+' + '.join(names)+'\n| draft | '+' | '.join(f'{a:g} to {min(b,1):g}' for a,b in zip(E_,E_[1:]))+' | all |\n|'+'---|'*(len(E_)+1))
    for i in range(3):
        d=np.array([(T[n].conf[a][i],T[n].ok[a][i]) for n in names for a in T[n].A if i==0 or T[n].ok[a][i-1]]); r=[]
        for a,b in list(zip(E_,E_[1:]))+[(0,2)]:
            q=d[(d[:,0]>=a)&(d[:,0]<b)]; r.append(f'{len(q)}: {q[:,0].mean():.2f} -> {q[:,1].mean():.2f}' if len(q) else '-')
        print(f'| {i+1} | '+' | '.join(r)+' |')
