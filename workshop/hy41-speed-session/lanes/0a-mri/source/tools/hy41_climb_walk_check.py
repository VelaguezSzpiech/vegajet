# SPDX-License-Identifier: AGPL-3.0-only
"""Bound the peer box offset and both lookahead streams, then compare replays."""
from pathlib import Path
import os,json,struct
R=Path(os.environ['HY_BUILDS']); D=R/'astra3';baseptr={}
for k in (2,3,4):
 layers=set()
 for line in (R/f'split9/krow/e{k}.txt').read_text().splitlines():
  p=line.split()
  if p[0]!='LAUNCH' or 'split_first2_walk' not in p[3]:continue
  l=int(p[2]);layers.add(l);a=bytes.fromhex(p[8]);z=struct.unpack_from('<IIQQ6I4H',a,192)
  assert z[4]==k and z[9]==58240
  for peer,x in enumerate(z[2:4],1):
   off=6*14*22*16+(l&1)*3*261*16
   addr=x-off;assert baseptr.setdefault(peer,addr)==addr and addr>>40==peer+1
   assert addr<=x and x+(k-1)*58240+258*16<=addr+4*58240
  for c,rows in enumerate(((168,520),(168,520),(176,496))):
   for m in range(k):
    start=m*58240+6*14*22*16+((l&1)*3+c)*261*16
    assert start+sum(rows)//8*3*16<=4*58240
for units in range(1,21):
 # BF16: both halves indexed by the same clamped row, advance once before prefetch.
 # Q8: two slots, refilled immediately after consumption (K2) or before use of the other (K4).
 for depth in (1,2):
  seq=list(range(units))+[units-1]*3
  q=seq[:depth];i=depth
  for row in range(units):
   assert q.pop(0)==row and seq[i]<units;q.append(seq[i]);i+=1
assert len(layers)==41
for l in (1,17,36):
 def load(v):return json.loads((D/v/f'results-{l}.json').read_text())
 ref=load('wbase');old=[0.]*3;new=[0.]*3
 for k,w in [(2,16),(3,14),(4,31)]:
  db=load('w212320' if k==2 else 'w44128');assert db['version']==ref['version']=='d6476e8ccf61'
  for c in range(3):
   key=f'{c}-{k}';a,h=ref['cases'][key];b,j=db['cases'][key];assert h==j
   old[c]+=a*w*41/75;new[c]+=b*w*41/75
 gain=max(old)-max(new);print(l,ref['version'],old,new,'gain',gain,'round',12275-gain)
 assert gain>=15
