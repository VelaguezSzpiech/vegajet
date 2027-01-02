# every MEASURED dense Q8/F32 launch of card 0 (v5 64, v6 64, v7 128) against: columns a wave walks one after the other, scalar misses a cache, arithmetic, constant
import re,numpy as np
from itertools import combinations
P='/srv/dev/projects/hy41-flash/prefill/work/cards/'; R=[]
def add(f,tag,N,names):
    for l in open(P+f):
        m=re.match(r'  vj_hy41_pre_(gemm\w+)\s+(\d+) x (\d+)\s+([\d.]+) us',l)
        if m: R.append([tag,m[1],int(m[2]),int(m[3]),float(m[4]),N])
add('v5-64-c0.log','v5',64,0); add('v6-64-c0.log','v6',64,0); add('v7-64-c0.log','v7',64,0); add('v7-128-c0.log','v7',128,0)
# matrix by (kind, gx): columns; gy = groups of 32 x mats x chunks
C={16:3072,9:3072,88:1024,44:1024,104:3072,60:3072,40:3072,24:3072}
D=[]
for tag,kn,gx,gy,us,N in R:
    G=N//32; mats=1
    if kn=='gemm_f32' or (gx==8 and gy==12): cols=3072
    elif gx==8: mats=22 if gy in (44,132,88) and not (gy==88 and N==128 and False) else 11; cols=192
    elif gx==4: cols=512; mats=22 if gy in (44,176) else 11
    elif gx==48: cols={(64,22):5632,(64,12):None,(64,2):512,(64,16):512,(64,6):1536,(128,44):5632,(128,24):2816,(128,16):512,(128,12):1536}[N,gy]
    else: cols=C[gx]
    if cols is None: cols=2816 if us>200 else 1536
    chunks=gy/(G*mats)
    if gx in(8,4) and mats==22 and chunks!=int(chunks): mats=11; chunks=gy/(G*mats)
    if gx in(8,4) and kn!='gemm_f32' and cols<600:       # window 22 or sparse 11 heads: chunk must divide the columns in steps of 64
        ok=[m for m in (22,11) if gy%(G*m)==0 and (cols/(gy/(G*m)))%64==0]; 
        if len(ok)!=1: continue
        mats=ok[0]; chunks=gy/(G*mats)
    w=gx*gy; ch=min(512,cols/chunks) if chunks>=1 else cols
    al=w*ch*32*1.06*4/240/1725; per=1-(1-1/24)**gx; miss=2*ch*gy*per/1725; rounds=max(1,w/960)
    D.append((tag,N,kn,gx,gy,ch,us,al,ch*rounds,miss))
us=np.array([d[6] for d in D]); X=np.array([[d[7],d[8],d[9],1] for d in D]); names=['arithmetic','columns a wave (x rounds), cycles','misses a cache, cycles','constant us']; X[:,1]/=1725
for s in ((0,3),(0,2,3),(0,1,3),(0,1,2,3),(1,2,3)):
    c,*_=np.linalg.lstsq(X[:,s]/us[:,None],np.ones(len(us)),rcond=None); e=np.abs(X[:,s]@c/us-1); print(', '.join(f'{names[i]} {v:.2f}' for i,v in zip(s,c)),f'| error mean {e.mean():.0%} worst {e.max():.0%}, {len(us)} launches')
for d,p in zip(D,X[:,s]@c): print(d[0],d[1],d[2][5:],f'{d[3]}x{d[4]} waves {d[3]*d[4]} columns {d[5]:.0f} us {d[6]} fit {p:.0f}, cycles a column {d[6]*1725/d[8]:.0f}')
