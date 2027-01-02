from pathlib import Path
import os,json,struct
from collections import defaultdict, Counter
w=Path(os.environ['W'])
exec((w/'sfxprobe.py').read_text().split('for side in')[0])
for f in [Path('../wave/freq64.ids')]+sorted((w/'lex').glob('*.ids')):
 p=set(map(int,open(f)));ss=[]
 for side in [1,3]:
  g=d[250007,side,2,5][:10];extra=miss=0
  for r in g:
   for x in r['ids']:
    miss+=x not in p
    extra+=x in v and x not in p
  ss.append((miss,extra))
 print(f.stem,len(p),len(v&p),ss)
