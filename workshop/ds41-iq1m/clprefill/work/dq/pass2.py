"""pass2.py  whole draft pass with the new scratch layout (p8f), 2 to 6 rows.
 today: MEASURED card 0 (dqtoday1 for the ratio, dqlines1 pairs); cards 1, 2: six rows MEASURED (comb2.p1200), other row counts by the ratio of card 0.
 new:   2 to 4 rows card 0 MEASURED (dqlines1, kernels unchanged there); 5 and 6 rows SIMULATED + constant (fit.py), x worse. Cards 1, 2: x simulated ratio of the shapes.
 Per layer the slowest card counts, x 0.949 share on the critical path, 40 layers. Six rows: a separate state mix costs 9 us."""
import re
from fit import M,g
from pass_ import SIX,SH,MIXED,REAL
T=dict(q_b=[37.45,39.13,43.14,50.13,54.79],o_a=[31.87,32.90,36.16,42.84,43.67],o_b=[36.0,39.31,43.32,48.91,52.18]); ADD=5.9
sim=lambda m,s: g(f'o/n7.{m}{s}.json','p8l') if m>=5 else g(f'o/f{m}{s}.json') or g(f'o/p{m}{s}.json')
def ops(m,worse=1,mix=9,T=T,NEW=None):
    """per matrix (today, new), slowest card; NEW: measured times of card 0 instead of the forecast"""
    r={}
    for op in M:
        old=new=0
        for c in (0,1,2):
            now=T[op][m-2]*(SIX[c][op]/T[op][4] if c else 1); s0,s=SH[0][op],SH[c][op]
            n0=NEW[op][m-2] if NEW else M[op][1][m-2] if m<5 else (sim(m,s0)+ADD)*worse; n=n0*(sim(m,s)+ADD)/(sim(m,s0)+ADD)
            if op=='q_b' and c==0 and m==6: now=MIXED; n+=mix
            old=max(old,now); new=max(new,n)
        r[op]=(old,new)
    return r
def layer(m,worse=1,**k): return sum(a-b for a,b in ops(m,worse,**k).values())
def per_pass(f): p={m:f(m)*40*.949 for m in REAL}; return p,sum(n*p[m] for m,n in REAL.items())/sum(REAL.values())
if __name__=='__main__':
    for w in (.9,1,1.15,1.25,1.4):
        p={m:layer(m,w)*40*.949 for m in REAL}; print(f'5 and 6 rows x {w}: '+' '.join(f'{m} rows {v:.0f}' for m,v in p.items())+f' | mix {sum(n*p[m] for m,n in REAL.items())/53:.0f} us per pass')
