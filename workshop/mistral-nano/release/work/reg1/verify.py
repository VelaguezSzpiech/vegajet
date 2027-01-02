import os,json,hashlib
from pathlib import Path
for m in range(8,31):
 p=Path(f'long20_reg{m}.co')
 cfg=[]
 for d in ['tune2','widths']:
  for r in json.load(open(d+'/autotune_results.json'))['compiled']:
   if r['ok'] and Path(r['hsaco']).read_bytes()==p.read_bytes():cfg.append(r)
 r=cfg[0];assert r['macros']['WIDTH']==m and r['vgpr']<=48
 print(m,r['macros']['ILP'],r['macros']['L1'],r['vgpr'])
