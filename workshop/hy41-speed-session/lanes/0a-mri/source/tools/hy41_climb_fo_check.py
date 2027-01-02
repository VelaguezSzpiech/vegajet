# SPDX-License-Identifier: AGPL-3.0-only
"""Require exact outputs and positive aggregate gains on independent layers."""
import os,sys,json
from pathlib import Path
D=Path(os.environ['HY_BUILDS'])/'astra3'; arms=sys.argv[1:];assert [a[:2] for a in arms]==['f2','f3','f4']
for layer in (1,17,36):
 def load(v):return json.loads((D/v/('results'+('' if layer==1 else f'-{layer}')+'.json')).read_text())
 ref=load('fbase'); old=[0.]*3;new=[0.]*3
 for k,(arm,w) in enumerate(zip(arms,[16,14,31]),2):
  db=load(arm);assert db['version']==ref['version']
  for g in range(48):assert sorted((i+g*(int(arm[2:])>>4))&7 for i in range(8))==list(range(8))
  for c in range(3):
   key=f'{c}-{k}';a,h=ref['cases'][key];b,j=db['cases'][key];assert h==j
   old[c]+=a*w*41/75;new[c]+=b*w*41/75
 gain=max(old)-max(new);print(layer,ref['version'],old,new,'gain',gain,'round',12275-gain)
 assert gain>=15 and all(a>b for a,b in zip(old,new))
