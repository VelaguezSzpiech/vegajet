#!/usr/bin/env python3
"""simall.py LIST MODS CARD OUT   every distinct launch of a merged pass (kernel, groups, purpose) once: us, MB from card memory, MB out of the L2. Without sites, choice and experts (they need contents)."""
import sys,json; sys.path[:0]=['/srv/dev/projects/irongate/sim','/srv/dev/projects/hy41-flash/decode3/work/en2new']
from real import *
lst,mods,c,out=sys.argv[1:]; fn=load(mods.split(',')); m=Mem(lst); R={}
for i,x in enumerate(m.runs): R.setdefault((x[2],x[3],x[4],x[5]),[0,x])[0]+=1
r={'version':card.version()}
for (k,w,gx,gy),(n,x) in sorted(R.items()):
    if any(s in k for s in ('site','pick2','gu_','down_','engram3','rk_screen')): r[f'{k[8:]}|{w}|{gx}x{gy}']=[n]; continue
    try: f=m.launch(fn,x,{'dram':520.}); r[f'{k[8:]}|{w}|{gx}x{gy}']=[n,f['us'],f['dram_b']/1e6,f['l2_b']/1e6]
    except Exception as e: r[f'{k[8:]}|{w}|{gx}x{gy}']=[n]; print('FAILED',k,str(e)[:200],flush=True)
    m.seg.clear(); json.dump(r,open(out,'w'),indent=0); print(k,w,r[f'{k[8:]}|{w}|{gx}x{gy}'],flush=True)
json.dump(r,open(out,'w'),indent=0); print('DONE')
