"""FORECAST, not observed routing. TP3 rank 0; one chat, independent uniform top-8 sets across rows."""
from math import comb
for m in (2,3,4,16,32):
    p = 8/256
    tasks = 256*sum(((i+3)//4)*comb(m,i)*p**i*(1-p)**(m-i) for i in range(1,m+1))
    sh = (m+3)//4
    elems = 40*192*2048
    lo = elems*(tasks*(2*.625+.75)+sh*3*34/32)
    hi = elems*(tasks*(2*.75+.875)+sh*3*34/32)
    old = elems*2*40/32*4*(tasks+sh)
    new = elems*2*40/32*9*m
    wgs = 40*(m*8+sh+8)*128
    ar = 80*m*1024*8*2
    state = 30*12*128*128*4*2
    print(f'M={m} routed tasks/L {tasks:.2f} + shared {sh}; 160 MoE launches (240 incl router); weights {lo/1e9:.2f}..{hi/1e9:.2f} GB; up LDS activation requests {old/1e9:.2f}->{new/1e9:.2f} GB; down groups {wgs}->{wgs//2}; AR 80 launches x8 outgoing {ar/1e6:.2f} MB ({ar/6.85e6:.2f} ms floor); GDN+conv 60 launches state {state/1e6:.2f} MB')
