"""Cross-check all matching live trajectories separately without changing any selection."""
import itertools,json
from pathlib import Path
w=Path(__file__).absolute().parent
t=json.loads((w/'turns.json').read_text())
d=json.loads((w/'decision.json').read_text())
assert len(t)==43 and d['decision']=='DROP'
rows={}
for a in t:
 if not a['responses']: continue
 group=a['trial'] if a['k'] else 'raw'
 key=(a['op'],a['c'],a['label'],a['scale'])
 for r in a['responses']:
  k=(*key,r['id'])
  assert group not in rows.setdefault(k,{})
  rows[k][group]=r['ids']
assert len(rows)==55 and all(set(x)=={'raw','first','test','last'} for x in rows.values())
out=['# Independent replay comparisons','','MEASURED on the completed 43 turns. Compare entire sequences, including reasoning, EOS and any capped prefix. Original raw K0 precedes the three K2 arms.','',
'| Active | Comparison | Entire replies equal | First difference in direct prose and code |','|---:|---|---:|---|']
for c in [1,10]:
 for i,j in itertools.combinations(['raw','first','test','last'],2):
  subset={k:x for k,x in rows.items() if k[1]==c}
  equal=0;bad=[]
  for k,x in subset.items():
   a,b=x[i],x[j]
   if a==b:equal+=1;continue
   n=next((r for r,(f,g) in enumerate(zip(a,b))if f!=g),min(len(a),len(b)))
   if k[0]=='direct':bad.append(f'{k[2]}[{k[4]}] at {n}')
  out.append(f"| {c} | {i} vs {j} | {equal}/{len(subset)} | {', '.join(bad) if bad else 'No differences'} |")
out+=['','The one-chat raw control is invalid for a lossless speed claim, even with no training changes. The single active slot uses the golden ten-slot dispatcher. Scalar and batched dispatches differ. There is no evidence isolating an individual kernel here. The ten-chat comparisons clear live replay but fail the 5% speed gate. This is separate from the Fast tests using canonical single-row dispatch.']
(w/'control-check.md').write_text('\n'.join(out)+'\n')
