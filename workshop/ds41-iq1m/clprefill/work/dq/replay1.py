"""replay1.py TRACE ARM   one row, same replay as replay.py. The trace has o_a and o_b as two launches; live they are one joined launch, 40.5 us MEASURED on card 0 (mega15e),
so today = traced pair x 40.5 / traced pair of card 0. New = traced x p8 / today (dqwhole1, card 0; cards 1 and 2 with the same ratios, DERIVED).
q_b: dqwhole1 reads today's kernel 2.5 us higher than the trace. (hi) ratio 19.58/25.16; (lo) new launch taken as 19.58 us as measured."""
import sys,statistics as st,collections
trace,arm=sys.argv[1],sys.argv[2]; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clattn/work'); sys.argv=['d',trace,'1',arm]
import dagbase as D
g=collections.defaultdict(list); X=[]
for x in D.res:
    N,dep,pure,role,Q,T,first,ht,by=D.build(x); step=lambda p:D.span(N,dep,p,Q,first,lambda q,i:True)[0]+ht; last=collections.defaultdict(list); kd={}
    for k in N:
        if role.get(k)=='q_b': kd[k]='q_b'
        elif role.get(k)=='o_a o_b post' and k.n.startswith('dense_q5k'): last[k.r,k.layer].append(k)
    for v in last.values(): v.sort(key=lambda k:k.s); assert len(v)==2; kd[v[0]]='o_a'; kd[v[1]]='o_b'
    assert len(kd)==360; pair=sum(pure[k] for k,o in kd.items() if o!='q_b' and k.r==0)/40; qb=sum(pure[k] for k,o in kd.items() if o=='q_b' and k.r==0)/40; X.append((T,step(pure),pair,qb))
    old=dict(pure)
    for k,o in kd.items():
        if o!='q_b': old[k]=pure[k]*40.5/pair
    for how,q in (('hi',19.58/25.16),('lo',min(1,19.58/qb))):
        new=dict(pure)
        for k,o in kd.items(): new[k]=pure[k]*{'q_b':q,'o_a':17.63/19.38,'o_b':19.32/22.67}[o]
        g[how].append(step(old)-step(new))
print('traced, replay, o_a+o_b, q_b card 0:',[round(st.mean(v),1) for v in zip(*X)],'| one row saves lo',round(st.mean(g['lo'])),'hi',round(st.mean(g['hi'])),'us per step')
