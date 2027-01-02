# FORECAST on synthetic inputs. Times at the smaller row counts model a slice, not the exchange or rank waits.
from pathlib import Path
D=Path(__file__).parent
for m in (30,16,14,8,4):
 def read(i):
  p=D/f'f{m}-{i}.log'
  if not p.exists():return {}
  return {r[6:]:float(u) for r,g,k,u,*_ in (l.split() for l in p.read_text().splitlines() if l.startswith('vj_q4_'))}
 try:
  old,st,sh,pl,w=map(read,range(5))
  root=10*sum(old.values()); stride=10*sum(st.values())-9*st['index_plan']; share=(root+10*sum(sh.values()))/2-4*sh['index_plan']; plane=root+10*(pl['index_plane']-old['blocks_packed'])
  print('M',m,'old stride share5 plane +select; then savings',*(round(x,2) for x in (root,stride,share,plane,root-stride,root-share,root-plane)))
  if w: print('attention old/reuse',*(round(10*sum(x for k,x in w.items() if k.startswith('reuse')==b),2) for b in (False,True)))
 except KeyError:continue
