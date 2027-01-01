import os,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['P'])/'tools/m5n'))
from fast_report import *
root=Path(os.environ['B']);meta=json.loads((root/'pi-fixture/manifest.json').read_text())
arms=parse(root/(sys.argv[1]+'.log'));tok=Tekken(TOKENIZER)
for a in arms:
 if a['op']=='recall' and 'total' in a:
  for row in stats(a,tok,meta):print('recall',a['stop'],a['c'],a['m'],a['exact'],row['i'],row['generated'],row['visible'],row['correct'],row['expected'],row['found'])
 if a['op']=='decode' and 'total' in a:
  for r in a['results'].values():
   if len(r['ids'])!=256:print('BAD WIDTH',a['name'],a['c'],a['stop'],len(r['ids']))
