from collections import defaultdict, Counter
from pathlib import Path
import sys
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse
for a in parse(Path(sys.argv[1])):
 if a['op']!='tags' or a['stop']!=8192 or not a['tags']:continue
 events=defaultdict(list)
 for r in a['tags']:
  if r['rank']!=0:continue
  name,num=r['kernel'].split('#')
  events[int(num)]=[r['layer'],name.removeprefix('vj_m5n_'),r['names'],r['weights'],r['ms']]
 sums=Counter();counts=Counter();traffic=Counter()
 for i,(l,k,n,w,t) in events.items():
  if k=='collapse' and i-1 in events:
   prev=events[i-1]
   n=prev[2]+' after '+prev[1]
  if k in ('tile2d','once_strip4','once_strip8','roll_strip4','collapse','slim_down4','compact_down'):
   sums[k,n]+=t;counts[k,n]+=1;traffic[k,n]+=w
 print('MEASURED instrumented rank0 aggregate, prior to critical path normalization. ms and MB. Label follows group opener and can include concurrent work.',a['variant'],a['m'])
 for x,ms in sums.most_common():print('%20s %40s %4d %.4f  %7.2f'%(*x,counts[x],ms,traffic[x]/1e6))
