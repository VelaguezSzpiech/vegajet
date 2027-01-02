# Parse step medians on the latest table-aware benchmark. Keep nonzero major fault arms out of the decision.
from pathlib import Path
import sys,re
text=Path(sys.argv[1]).read_text()
rows={16:[],30:[]};disk=None;arm='off'
for line in text.splitlines():
 if line.startswith('SWITCH VJ_Q4_MOE_'):arm=line.split('=',1)[1] or 'off'
 if line.startswith('DISK reads since the last result:'):disk=int(line.split(':')[-1])
 r=re.match(r'RESULT chats=(\d+).*step median ([0-9.]+) p95 ([0-9.]+)',line)
 if r:
  m=int(r[1]); print('arm',arm,'chats',m,'median',r[2],'p95',r[3],'faults',disk)
  if disk==0: rows[m].append((arm,float(r[2])))
  disk=None
for m,results in rows.items():
 if len(results)>=2 and results[-2][0]=='off' and results[-1][0]!='off':
  a,b=results[-2][1],results[-1][1];print(f'MEASURED clean warm {m}: {a:.2f} -> {b:.2f} ({b-a:+.2f} ms)')
 else:print(m,'No clean warm pair')
for line in text.splitlines():
 if line.startswith('EXACT'):print(line)
