import os,statistics as st
from pathlib import Path
w=Path(os.environ['W'])
for side in [1,3]:
 a=[]
 for wave in ('sparse7','lex8','map9'):
  arm=f'250007 {side} 2 5 | '
  res=[list(map(float,l.removeprefix(arm).split()[:5])) for l in (w/(wave+'.txt')).read_text().splitlines() if l.startswith(arm)]
  assert len(res)==2
  a.extend(res)
  print(side,wave,res)
 print('median of six', [round(st.median(x),5) for x in zip(*a)])
 print('min over six', [min(x) for x in zip(*a)])
