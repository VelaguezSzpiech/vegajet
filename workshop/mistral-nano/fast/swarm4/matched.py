"""Restrict a profile comparison to identical raw-covered N,M,workload cases."""
import json
from pathlib import Path
from collections import defaultdict
all_rows=defaultdict(dict)
for source in ['suite-all','suite-250']:
 for rec in map(json.loads,open(source+'.jsonl')):
  arm=rec['arm']
  for x in rec['metrics']:
   if not x['exact']:continue
   key=x['regime'],x['N'],x['M'],x['case_id']
   item=dict(**x,engine='nano',arm=arm)
   assert all_rows[key].setdefault(arm,item)==item
with open('matched.jsonl','w') as f,open('coverage.md','w')as g:
 print('# Scope of the one-load suite comparison\n',file=g)
 print('Only 256-visible cases with a same-target, identical raw replay can enter. The original profiles use the corresponding staged replay only where the complete 640-position teacher trace matches bit for bit. Peak verify rows M and session count N must match. The general shape table comes from the paired Card 0 kernel tests. This suite compares end-to-end speed for requested profiles. It cannot change the user’s precision, adapter choice or model. The raw-covered rows with one eligible profile are evidence of correctness only.\n',file=g)
 print('Regime | N | Peak M | Case | Paired speed candidates\n---|---:|---:|---|---',file=g)
 for k,arms in sorted(all_rows.items()):
  print(' | '.join(map(str,k))+' | '+', '.join(sorted(arms)),file=g)
  if len(arms)>1:
   for arm,x in sorted(arms.items()):print(json.dumps(x),file=f)
