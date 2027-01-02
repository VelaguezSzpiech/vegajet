from collections import Counter
import sys
import re
for m in [1,4,8,12]:
 rate=Counter();weights=Counter();counts=Counter()
 enabled=False; used=0
 for line in open(sys.argv[1]):
  if line.startswith('FAST_ARM '):
   if used:break
   enabled=line.startswith('FAST_ARM tags fixed 8192 1 '+str(m)+' ')
  if enabled and line.startswith('TAG_MRI '):
   _,_,dev,label,ms,w,count,names=line.split()
   if dev!='0':continue
   used+=1
   key=label.split("/")[1].split("#")[0]+str(int(w)//100000)
   if any(x in key for x in ['tile2d','compact_down','collapse','once10']):
    rate[key]+=float(ms);weights[key]+=int(w);counts[key]+=float(count)
 print(m,used,[(k,round(v,3),weights[k]//1000000,int(counts[k]))for k,v in rate.most_common(16)])
