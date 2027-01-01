# once9.py   paper: unpack an expert once for all its tiles, or another form for the leftover tokens. trace64a, 12 batches, 41 layers. DERIVED
from fit6 import *; import collections
from trace5 import E
u=768.; UP=CY*(v+l)*B*G/60; MA=CY*m*B*G/60
print('unpacking by tile size, us a token (counted instructions):',{t:round(UP[T==t].sum()/u,1) for t in (8,4,2,1)},'sum %.0f'%(UP.sum()/u)); print('products:',{t:round(MA[T==t].sum()/u,1) for t in (8,4,2,1)})
tl=di=0; rep=0.; repA=collections.Counter(); U1={}
for i,r in enumerate(R): U1[r[0],r[1],r[2],r[3],r[4]]=(CY*(v[i]+l[i])*B[i]*(r[6]/r[5] if r[5] else 0)/60)
for (p,L_),c in E.items():
    q=c%8; n=(c//8)+(q>0); tl+=n.sum(); di+=(n>0).sum()
    for (pp,ll,d,f,t),x in [(k,x) for k,x in U1.items() if k[0]==p and k[1]==L_ and k[4]==8]: rep+=x*(n-(n>0)).sum()
nb=len({k[0] for k in E}); print('tiles %.0f a batch, distinct experts %.0f, so %.1f %% of the unpacking is a repeat: %.1f us a token'%(tl/nb,di/nb,100*(1-di/tl),rep/u))
h=collections.Counter(); [h.update(c[c>0].tolist()) for c in E.values()]; s=sum(h.values()); print('experts by tokens (%):',' '.join('%d:%.1f'%(k,100*h[k]/s) for k in sorted(h) if k<17),'more: %.1f'%(100*sum(v_ for k,v_ in h.items() if k>16)/s))
iq=np.array([r[3]=='iq4xs' for r in R]); small=T<=2
print('unpacking of tiles of 1 and 2: IQ4_XS %.1f, formats with code books %.1f'%(UP[iq&small].sum()/u,UP[~iq&small].sum()/u))
rd=256*B*by*60/842e3*G/60; print('weights of tiles of 1 and 2 at 842 GB/s %.1f, at 522 GB/s %.1f; their arithmetic with unpacking %.1f, without unpacking %.1f; their time today %.1f'%(rd[small].sum()/u,rd[small].sum()/u*842/522,(UP+MA)[small].sum()/u*1.11,MA[small].sum()/u*1.11,y[small].sum()/u))
b=lambda a_:np.maximum(a_*1.11,rd*842/522)
for nm,a_ in (('today, rounds even',UP+MA),('tiles of 1 and 2 without any unpacking',np.where(small,MA,UP+MA)),('IQ4_XS as pairs of floats from LDS, all tiles',np.where(iq,UP*(22+128+183)/790,UP)+MA),('the same, tiles of 1 and 2 only',np.where(iq&small,UP*(22+128+183)/790,UP)+MA)): print('  %-48s %.0f'%(nm,b(a_).sum()/u))
for nm,q_ in (('weights at 842 instead of 522 GB/s',842/842),('at 650 GB/s',842/650)): print('  %-48s %.0f'%(nm,np.maximum((UP+MA)*1.11,rd*q_).sum()/u))
print('  %-48s %.0f'%('842 GB/s AND no unpacking in tiles of 1 and 2',np.maximum(np.where(small,MA,UP+MA)*1.11,rd).sum()/u))
