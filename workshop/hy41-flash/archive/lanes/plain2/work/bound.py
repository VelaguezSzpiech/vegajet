#!/usr/bin/env python3
"""How fast can an exact step be if a launch may read weights before its input is there? One card, time steps of 0.1 us.
Chain of real dependencies (each needs the RESULT of the one before): only these count as latency. Reading: one channel at BW, in chain order; the
reads of any later stage may run ahead while no more than CAP MB are held unconsumed. Expert weights: address known only after the choice, or guessed
(share HIT right; the rest is read after the choice; a wrong guess costs its reading). Assumptions, not measurements: S, M, CAP, HIT."""
import model as m
from functools import lru_cache
BW=862.
def chain(l,S,M,split,cut):
    t=m.layer(l,set()); r=lambda k:t[k][1] if k in t else 0.
    k=(LAYERS-166-156)/LAYERS if split else 1.                     # still to split: q_a 166, routed_up 156 (split/work/DESIGN.md); router and routed_down (253) are split in the base
    c=[('meetA',M,0),('in',S,r('in4')),('norm+q_b+k_b',S*(1 if cut else 3),r('q_b')+r('k_b')),('scores',S,r('core')),('values',S,r('values')),('out',S,r('out')),('meetB',M,0)]
    if l==0: c+=[('dense',3*S,r('dense'))]
    else: c+=[('rows+choice',S+CH,r('ffnin')),('gu',S,r('gu')),('down',S,r('down')),('up',S,r('up'))]
    return [(n,L,b*k,n in('gu','down')) for n,L,b in c]
LAYERS=sum(v for l in range(42) for _,v,_ in m.layer(l,set()).values())   # reading in the layers of today's base
CH=5.                                                              # the choice: rows cross the cards once and are ranked
def run(S,M,CAP,HIT,split=True,cut=True,layers=42):
    q=[x for l in range(layers) for x in chain(l,S,M,split,cut)]; N=len(q); dt=.1; cap=CAP*1e6/BW/1e3   # cap in us of reading
    early=[]; late=[]
    for n,L,b,e in q: early.append(b*(HIT if e else 1)); late.append(b*(1-HIT) if e else 0.)
    wrong=[b*(1-HIT) if e and HIT>0 else 0. for n,L,b,e in q]       # guessed wrong: read for nothing, still occupies the channel
    early=[a+w for a,w in zip(early,wrong)]; got=[0.]*N; glate=[0.]*N; cur=0; lat=q[0][1]; t=0.; held=0.; nxt=0
    while cur<N:
        room=dt
        if late[cur]-glate[cur]>1e-9: d=min(room,late[cur]-glate[cur]); glate[cur]+=d; room-=d
        while room>1e-9 and nxt<N:
            if nxt<cur: nxt+=1; continue
            left=early[nxt]-got[nxt]
            if left<=1e-9: nxt+=1; continue
            d=min(room,left, left if nxt==cur else cap-held)
            if d<=1e-9: break
            got[nxt]+=d; room-=d
            if nxt!=cur: held+=d
        lat-=dt; t+=dt
        if lat<=1e-9 and early[cur]-got[cur]<=1e-9 and late[cur]-glate[cur]<=1e-9:
            cur+=1
            if cur<N: lat=q[cur][1]; held=max(0.,held-got[cur])
    return t
def total(*a,**k): return run(*a,**k)+144+116+30                    # head, Engram keys and values (floors) and their ends, nothing hidden there
if __name__=='__main__':
    P=lambda n,x: print(f'{n:86s} {x:6.0f} us {1e6/x:5.0f} tok/s')
    ch=lambda S,M,cut=True: sum(L for l in range(42) for _,L,_,_ in chain(l,S,M,True,cut))
    print('sum of the real latencies: S 2.4 M 8:',round(ch(2.4,8)),' S 1.5 M 4:',round(ch(1.5,4)))
    for sp in (False,True):
        print('--- reading',round((LAYERS-(322 if sp else 0))+260),'us;  each stage reads only AFTER its input is there: S 2.4 M 8 ->',round(ch(2.4,8)+LAYERS-(322 if sp else 0)+290),' S 1.5 M 4 ->',round(ch(1.5,4)+LAYERS-(322 if sp else 0)+290))
        for S,M in ((2.4,8.),(1.5,4.)):
            for CAP in (0,2,4,8):
                for HIT in ((0,) if CAP==0 else (0,.9)): P(f'stage {S} us, meeting {M} us, {CAP:2d} MB held ahead, experts guessed right {HIT}',total(S,M,CAP,HIT,sp))
