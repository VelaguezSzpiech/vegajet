"""trade.py: same card memory, fewer fixed experts, more cache slots. The N fixed experts used least in the fit captures move to RAM; their room becomes slots.
Slot size as today (largest expert at 4/9, 2/9, 4/9) or a pool per expert size (sized). RAM experts keep the 4/2/3 split."""
from mem import *
import statistics as st
order=sorted(hot,key=lambda k:cnt[k]/SZ[k[0]]); print('fixed experts never used in the fit captures',sum(cnt[k]==0 for k in hot),'of',len(hot))
slot=[max(SZ.values() if isinstance(SZ,dict) else SZ)*s/9 for s in (4,2,4)]; mean=st.mean(SZ[l] for l in range(40))
table('base 236',hot,236); table('bound: every RAM expert fetched once per text',hot,10**6)
for n in (100,200,400,800,1200):
    H=hot-set(order[:n]); room=sum(SZ[l] for l,_ in order[:n])/3; a=int(min(room/s for s in slot)); b=int(room/(mean*4/9))
    table(f'{n} fixed fewer, slots as today +{a}',H,236+a); table(f'{n} fixed fewer, sized slots +{b}',H,236+b)
