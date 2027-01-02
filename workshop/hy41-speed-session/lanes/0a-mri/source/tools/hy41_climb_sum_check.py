# SPDX-License-Identifier: AGPL-3.0-only
"""Combine draft sum and verifier input costs before taking worst rank."""
import json,os,sys
from pathlib import Path
D=Path(os.environ['HY_BUILDS'])/'astra3';v=sys.argv[1]
def get(arm,file):
 db=json.loads((D/arm/file).read_text());assert db['version']=='d6476e8ccf61';return db['cases']
for n in (9,32,47,83):
 old=[0.]*3;new=[0.]*3
 for k,w in [(2,16),(3,14),(4,31)]:
  a=get('ibase','results.json');b=get(f'i{k}96','results.json')
  for c in range(3):
   for l,count in [(0,12),(2,30)]:
    key=f'{c}-{k}-{l}';assert a[key][1]==b[key][1];old[c]+=a[key][0]*count*w/75;new[c]+=b[key][0]*count*w/75
 f=f'sum{n}.json';a=get('zbase',f);b=get(v,f)
 for c in range(3):
  for l in range(5):
   key=f'{c}-{l}';assert a[key][1]==b[key][1];old[c]+=a[key][0];new[c]+=b[key][0]
 delta=max(old)-max(new);print(n,old,new,'gain',delta,'round',12275-delta)
 assert delta>0 and (n!=32 or delta>=15)
