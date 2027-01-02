#!/usr/bin/env python3
# Price of batched prefill, FP32, three MI50, split of core/hy41_layout.hpp (whole heads; experts 512 inner rows per card; q_a, kv_a, router,
# routed_down, routed_up, indexer, HC in full on every card). DERIVED from the header; U = VALU instructions per weight besides the FMAs, counted in
# the compiled loops (loop.py); expert popularity is an ESTIMATE (Zipf exponent, argument 1). Occupancy is not in the 100 % column.
import numpy as np, sys
CU=60; CLK=1.725e9; IPS=CU*64*CLK; BW=840e9; X8=6.85e9; rng=np.random.default_rng(1); E2=1536*1536
Ugu={'IQ4_XS':1.92,'IQ3_S':4.2,'IQ3_XXS':3.9,'IQ2_S':4.3,'IQ2_XXS':4.2}; Udn={'IQ4_XS':1.94,'IQ3_S':5.2,'IQ3_XXS':3.9}; Uq8=2.6
BPW={'IQ4_XS':4.25,'IQ3_S':3.4375,'IQ3_XXS':3.0625,'IQ2_S':2.5625,'IQ2_XXS':2.0625}
GU=[(12,'IQ4_XS'),(11,'IQ3_S'),(10,'IQ2_S'),(3,'IQ3_XXS'),(5,'IQ2_XXS')]; UP=[(12,'IQ4_XS'),(11,'IQ3_S'),(9,'IQ2_S'),(4,'IQ3_XXS'),(5,'IQ2_XXS')]; DN=[(23,'IQ4_XS'),(11,'IQ3_S'),(7,'IQ3_XXS')]
# dense weights per token: split over the cards / repeated on each card
sp=30*(3072*16384*2+1024*16384+192*512*64+512*256*64)+12*(3072*8192*2+1024*8192+192*512*32+512*256*32)+41*3*3072*1536+3*3072*13824
rep=42*(3072*1024+3072*576)+12*(3072*128+1024*2048+2*128*128)+41*2*3072*1536; f32=41*3072*512+42*2*12288*13+12*3072*16
swa=30*64*512*1088; csa=12*32*2048*1088
skew=float(sys.argv[1]) if len(sys.argv)>1 else .6
def exp(B,sizes):
    p=np.arange(1,513)**-skew; p/=p.sum(); slots=touch=0.; N=12; tiles={T:0. for T in sizes}
    for _ in range(N):
        g=np.log(p)+rng.gumbel(size=(B,512)); c=np.bincount(np.argpartition(-g,16,1)[:,:16].ravel(),minlength=512); touch+=(c>0).sum()/N
        for n in c[c>0]:
            n=int(n)
            while n>0:
                T=next((t for t in sorted(sizes) if t>=n),max(sizes)); tiles[T]+=1/N; n-=T
    return tiles,touch
print('MAC per token G: dense split %.3f, dense repeated %.3f (x3), F32 %.3f (x3), window %.3f, sparse %.3f, experts %.3f'%tuple(x/1e9 for x in(sp,rep,f32,swa,csa,41*48*E2)))
need=sp+rep+41*48*E2+swa+csa+f32
print('FP32 ceiling at 1725 MHz, every weight once and attention at full windows: %.0f tok/s; with the repeated matrices %.0f'%(3*IPS/need,3*IPS/(need+2*(rep+f32))))
print('us per token on each card (cards run in parallel):  B | dense split | repeated | experts (read limit) | window | sparse | F32 | link x8 | sum -> tok/s at 100 %, at 85 % occupancy | experts touched')
for name,Bs,sizes in(('tiles 4/8/16',(32,64,128,256,512,1024,2048),(4,8,16)),('tiles 1/2/4/8/16',(32,64,128,256),(1,2,4,8,16))):
    print(name)
    for B in Bs:
        tl,touch=exp(B,sizes); T=min(B,32); q=(T+Uq8)/T
        inst=0.
        for l,U in((GU,Ugu),(UP,Ugu),(DN,Udn)):
            for n,f in l: inst+=n*E2*sum(k*(t+U[f]) for t,k in tl.items())
        rd=touch*E2*sum(n*BPW[f] for l in(GU,UP,DN) for n,f in l)/8/3/BW/B*1e6
        u=[sp*q/3,rep*q,inst/B/3,swa*1.25*1.05/3,csa*1.1/3,f32*1.05]; u=[x/IPS*1e6 for x in u]
        u[2]=max(u[2],rd); S=sum(u); link=42*2*3072*2*4/X8*1e6
        print('%5d | %3.0f | %3.0f | %3.0f (%3.0f) | %3.0f | %3.0f | %3.0f | %3.0f | %4.0f -> %4.0f, %4.0f | %3.0f'%(B,u[0],u[1],u[2],rd,u[3],u[4],u[5],link,S,1e6/S,.85e6/S,touch))
