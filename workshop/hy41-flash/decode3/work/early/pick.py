#!/usr/bin/env python3
"""pick.py LIST MODS   us of walk and pick of layer 12 of a merged pass, card 0 (peers' cells valid: no link wait), and the time each group of the walk ends."""
import sys,struct,os,json
sys.path.insert(0,'/srv/dev/projects/hy41-flash/decode3/work/en2new')
from real import *
lst,mods=sys.argv[1:3]; fn=load(mods.split(',')); print('simulator',card.version())
m=Mem(lst); R=[x for x in m.runs if x[1]==12 and 'split_' in x[2]]
for x in R: print(x[1:7],len(x[7]))
for x in R[:1]:
    r=m.launch(fn,x,{"dram":520.0},x[2]); print({k:(v if not hasattr(v,'__len__') or len(v)<20 else f'len {len(v)}') for k,v in r.items()})
