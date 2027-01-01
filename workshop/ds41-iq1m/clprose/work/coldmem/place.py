"""place.py GB OUT: S315_draft240GiB.place plus the RAM experts used most per byte in the fit captures, GB per card more. Test texts are not used."""
import sys
from mem import *
gb,out=float(sys.argv[1]),sys.argv[2]; left=gb*1e9*3; add=set()
for k in cold:
    if SZ[k[0]]<=left: add.add(k); left-=SZ[k[0]]
    elif left<4.9e6: break
src=[l.split() for l in open(Q/'S315_draft240GiB.place')]
with open(out,'w') as f:
    for a,b,z,h in src: f.write(f"{a} {b} {z} {1 if h=='1' or (int(a),int(b)) in add else 0}\n")
print('added',len(add),'experts,',sum(SZ[l] for l,_ in add)/3e9,'GB per card, never used in the fit captures among them',sum(cnt[k]==0 for k in add)); table('new placement',hot|add,236)
