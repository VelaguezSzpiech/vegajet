# DERIVED/ESTIMATE saving of VJ_IQ_MID_ROWS per step at m rows. Empty group 3.5 ns (sealed hw file). Tasks per layer = distinct experts of m neighbouring rows,
# measured only at six rows (408/19 = 21.5); smaller m by the same overlap model (each further row brings a constant share of new experts).
import math
lo,hi=0,1
for _ in range(60):
    q=(lo+hi)/2; n=6*sum(q**i for i in range(6)); lo,hi=(q,hi) if n<21.5 else (lo,q)
S=40.8 if False else None
six=dict(q1dn=(116.46-45.15)*4, xxs=(221.93-153.02)*2, gu1s=(344.47-269.85)*1, q1gu=6.73*19) # MEASURED one card, six rows
for m in range(2,7):
    t=6*sum(q**i for i in range(m)); e=3.5e-3
    grid=34*320*e + 19*(6*t-6*m)*32*e + m*4*560*e + m*2*320*e
    serial=(six['q1dn']+six['xxs']+six['gu1s'])*(m-1)/5   # each launch joined saves the same: ESTIMATE
    print(m,'tasks %.1f'%t,'empty groups %.0f us'%grid,'joined launches %.0f us'%serial,'sum %.0f us'%(grid+serial))
