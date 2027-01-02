# model4.py   the round model against the card run wide64a (64 rows, card 0): which term was wrong, corrected, then idea A and what is left. DERIVED/ESTIMATE, paper only
import re,sys,contextlib,io
from model3 import *
rows=[]
for s in open('/srv/dev/projects/hy41-flash/decode3/work/cards/wide64a.log'):
    m=re.match(r'MEASURED layer\s+(\d+) (up|down)\s+(\w+)\s+forwards\s+([\d.]+) ->\s+([\d.]+).*?backwards\s+([\d.]+) ->\s+([\d.]+)',s)
    if m: rows.append((int(m[1]),m[2],m[3],(float(m[4])+float(m[6]))/2,(float(m[5])+float(m[7]))/2))
assert len(rows)==10
q=unpack(np.load('x3_0.npy')); PO=[0,1,2,3,4,5,18,19]                       # the eight batches of the probe: positions 0..383 and 1152..1279
def mb(q,l,dr): return np.mean([layer(q,l,dr,TI[64][l][i]) for i in PO])
wide=lambda q:dict(q,l0=dict.fromkeys(F,q['l0']['iq4xs']))
print('q',{k:(round(v,2) if not isinstance(v,dict) else {a:round(b,1) for a,b in v.items()}) for k,v in q.items()})
print('layer dir format | today measured model ratio | new measured model ratio')
for l,d,f,t,n in rows: a,b=mb(q,l,d),mb(wide(q),l,d); print(f'{l:3d} {d:4s} {f:6s} | {t:6.0f} {a:6.0f} {a/t:.2f} | {n:6.0f} {b:6.0f} {b/n:.2f}')
# corrected term: today's formats wait after EVERY read (32 T reads of 8 words a block), so their waiting grows with T: L = B (l0 + lo T); IQ4_XS and the new form: B (l0' + l1 T)
import model3
OLD=F[:4]
def tile2(q,f,T,B,k):
    A=B*ops(f,T)*CY*q['u']*k; old=f in OLD and not q.get('new'); L=B*(q['l0'][f]+(q['lo'] if old else q['l1'])*T); M=256*B*LN[(f,B)]*64*k*60/BW; p=q['p']; return (L**p+A**p+M**p)**(1/p)
def unp(x): return dict(cu=x[0],cd=x[1],p=x[2],l1=x[3],u=x[4],lo=x[5],l0=dict(zip(F,x[6:11])))
model3.tile=tile2
new=lambda q:dict(q,new=True,l0=dict.fromkeys(F,q['l0']['iq4xs']))
def resid(x,card):
    q=unp(x); e=[mean(q,l,dr,32,4)/np.mean([D[(dr,l,c)] for c in range(3)])-1 for l in range(1,42) for dr in ('up','down')]+[(launch(q,'iq4xs',T,n,dr)/((a+b)/2)-1)*2 for N,dr,T,n,a,b in ONE]
    if card: 
        for l,d,f,t,n in rows: e+=[2*(mb(q,l,d)/t-1),2*(mb(new(q),l,d)/n-1)]
    return np.array(e)
ix=[i for i in range(20)]
for card in (0,1):
    x=least_squares(lambda x:resid(x,card),np.array([20,15,2.5,1.7,1.2,2.5]+[5.]*5),bounds=([0,0,1,0,1,0]+[0]*5,[60,60,8,10,2,12]+[40]*5)).x; q=unp(x); np.save(f'x4_{card}.npy',x)
    print('\nFITTED WITH the ten rows' if card else '\nWITHOUT the ten rows (a real forecast of them)',{k:(round(v,2) if not isinstance(v,dict) else {a:round(b,1) for a,b in v.items()}) for k,v in q.items()})
    for l,d,f,t,n in rows: a,b=mb(q,l,d),mb(new(q),l,d); print(f'{l:3d} {d:4s} {f:6s} | today {t:6.0f} {a:6.0f} {a/t:.2f} | new {n:6.0f} {b:6.0f} {b/n:.2f} | saved {t-n:5.0f} {a-b:5.0f}')
    S=lambda g,idx=PO:{d:sum(g(l,d,TI[64][l][i]) for l in range(1,42) for i in idx)/(64*len(idx)) for d in ('up','down')}
    out={'today':S(lambda l,d,s:layer(q,l,d,s)),'wide':S(lambda l,d,s:layer(new(q),l,d,s)),'wide + A':S(lambda l,d,s:joined(new(q),l,d,s)),'A alone':S(lambda l,d,s:joined(q,l,d,s))}
    print('us a token, 41 layers:',' | '.join(f'{n} up {v["up"]:.0f} down {v["down"]:.0f} sum {sum(v.values()):.0f}' for n,v in out.items()))
    z=new(q); pure=dict(z,l0=dict.fromkeys(F,0.),l1=0.,cu=0.,cd=0.); nolaunch=dict(z,cu=0.,cd=0.); a=S(lambda l,d,s:layer(z,l,d,s)); b=S(lambda l,d,s:layer(nolaunch,l,d,s)); c=S(lambda l,d,s:layer(pure,l,d,s)); print('left with wide: launches %.0f, waiting (with overlap) %.0f, arithmetic+unpacking+weights in rounds %.0f'%tuple(sum(u.values())-sum(v.values()) for u,v in ((a,b),(b,c),(c,{'x':0}))))
