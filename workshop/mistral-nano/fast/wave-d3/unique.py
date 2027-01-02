import json
from pathlib import Path
w=Path(__file__).parent
for j in [1,2,3]:
 m=str(j*4)
 d=json.loads((w/f'mass-{j}.json').read_text())
 base=d["baseline_k10"]["by_m"][m]
 print('M',m,'records',base['records'],'unique',base['unique_experts_total'],'groups',base['work_items_total'])
 for arm in d["sweeps"]:
  if arm['min_k']!=6 and arm['tail_mass_threshold']!=1:continue
  t=arm['by_m'][m]
  print(arm['min_k'],arm['tail_mass_threshold'],round(t['mean_k'],4),*[round(100*(1-t[k]/base[k]),2) for k in ['unique_experts_total','work_items_total']])
