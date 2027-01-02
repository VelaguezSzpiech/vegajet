# DEFAULT d6476e8ccf61 old private row probes and the historical trace of the same kernel.
from pathlib import Path
from collections import defaultdict
import csv
W=Path(__file__).parent
trace=defaultdict(float)
for r in csv.DictReader((W/'../../../swarm/mri/trace_launches.csv').open()):
 if r['context']=='118K' and r['chats'] in ('16','30') and r['drafts']=='0' and r['part'] in ('values','select','scores','index scan'):
  trace[r['kernel'],int(r['chats']),int(r['card'])]+=float(r['us'])
print('d6476e8ccf61 kernel M us/step MEASURED(max of summed cards) FORECAST pct_diff')
for m in (30,16):
 stats={}
 for name in (f'f{m}-4',f'f{m}-0',f'vupdated{m}'):
  lines=(W/f'{name}.log').read_text();assert 'TIME INVALID' not in lines and lines.strip()
  for line in lines.splitlines():
   if line.startswith('vj_q4_'):
    kernel,groups,n,us,*_=line.split();stats[kernel]=float(us)*10
 for kernel,t in stats.items():
  actual=max(trace[kernel,m,c] for c in (0,2))
  if actual:print(kernel,m,round(actual,2),round(t,1),f'{100*(t/actual-1):+.1f}%')
