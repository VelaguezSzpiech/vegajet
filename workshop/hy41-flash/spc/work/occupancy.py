"""Exact TSV route counts; M256 hypothetical wider plan not dispatched."""
from collections import Counter
from pathlib import Path
import os
src=Path(os.environ['DEV_BULK'])/'builds/hy41/ref/golden/prod/p2112.experts.tsv'
r={}
with src.open() as f:
 next(f)
 for l in f:
  layer,pos,tok,*ids=map(int,l.split()); assert len(ids)==len(set(ids))==16 and min(ids)>=0 and max(ids)<512
  r[layer,pos]=ids
for M in (64,128,256):
 tasks=Counter();weights=slots=active=0
 for pos in range(0,2048,M):
  for l in range(1,41): # no terminal logits block
   gs=66 if l<=5 else 82 if l<=15 else 98 if l<=18 else 110 if l<=29 else 136
   us=98 if l==15 else gs;ds=98 if l<=7 else 110 if l<=18 else 136
   counts=[Counter(e for m in range(a,a+64) for e in r[l,m])for a in range(pos,pos+M,64)]
   for e in range(512):
    ns=[x[e] for x in counts];n=sum(ns);active+=int(n>0)
    rest=sum(x%8 if x%8<3 else 0 for x in ns) if l>=19 else (n%8 if n%8<3 else 0)
    big=n-rest;tiles={8:big//8+int(big%8>4),4:int(0<big%8<=4),2:rest//2,1:rest%2}
    tasks.update(tiles);slots+=sum(t*k for t,k in tiles.items());weights+=sum(tiles.values())*3072*(gs+us+ds)
 print('M',M,'tiles/layer/batch', [round(tasks[t]/(2048//M*40),2) for t in (8,4,2,1)],'useful/slot',round(2048*16*40/slots,4),'routes/tile',round(2048*16*40/sum(tasks.values()),3),'active',active,'tile GiB/token/card',round(weights/2048/2**30,4))
