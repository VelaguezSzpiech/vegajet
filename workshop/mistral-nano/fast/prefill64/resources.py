from pathlib import Path
import re,sys
def scan(f):
 for line in open(f):
  if line.startswith('File: '):
   binary=line.split()[-1].split('/')[-1]
  else:
   m=re.match('^    \\.([a-z0-9_]+): +(.+?)\\s*$',line)
   if not m:continue
   k,v=m.groups()
   if k=='name': name=v
   if k=='private_segment_fixed_size':private=int(v)
   if k=='sgpr_spill_count':sgpr=int(v)
   if k=='vgpr_count':vgpr=int(v)
   if k=='vgpr_spill_count':
    yield binary,name,vgpr,private,sgpr,int(v)
print('co\tkernel\tvgpr\tprivate\tspill_s\tspill_v')
for row in scan(sys.argv[1]): print(*row,sep='\t')
