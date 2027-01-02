"""Check timing causality at last-arriver reductions, no simulator modifications."""
from pathlib import Path
import collections,sys,statistics,re
D=Path('/srv/dev-bulk/builds/hy41/astra/down')
for spec in sys.argv[1:]:
 n=768 if spec=='base' else int(spec.split('_')[0])
 for fmt in (23,21,18):
  path=D.parent/f'd{fmt}.isa' if spec=='base' else D/f'dp{spec}_{fmt}.isa'
  isa={int(addr,16):op for op,addr in re.findall(r'^\s*(\w+)\s+.*?// ([0-9A-F]+):',path.read_text(),re.M)}
  groups=collections.defaultdict(dict); end=0
  for line in open(D/f'{spec}_{fmt}.tl.{n}'):
   g,pc,t,z=line.split();p=groups[int(g)]; op=isa[int(pc,16)];t=float(t)/1725;z=float(z)/1725;end=max(end,z)
   if 'atomic_add' in op:p['atomic']=t
   if 'atomic' in p and op.startswith('buffer_load'):p.setdefault('read',t)
   if 'read' in p and 'global_store' in op:p['done']=t
   p['end']=z
  tiles=collections.defaultdict(list)
  for g,p in groups.items():
   if spec.endswith('_s'):
    flat=g%12*(n//12)+g//12;g=flat%24*(n//24)+flat//24
   if n==768:tile=((g>>5)+(g&7)*3+((g>>4)&1)*12)%24
   elif n==384:tile=((g>>4)+(g&7)*3)%24
   else: fan=n//24; tile=((g//fan)+(g%fan)*(24//fan))%24
   tiles[tile].append(p)
  assert len(tiles)==24 and len(groups)==n
  gap=[];adj=[];tail=[];impossible=[]
  for t,lst in tiles.items():
   w,=[p for p in lst if 'done' in p]; latest=max(p['atomic'] for p in lst);gap.append(latest-w['atomic']);adj.append(w['end']+gap[-1]);tail.append(w['end']-w['atomic']);impossible.append(max(latest-w['read'],0))
  print(f'{spec} {fmt} winners premature={sum(d>0 for d in gap)}/24 reads before all atomics issued={sum(d>0 for d in impossible)}/24 max missing {max(gap):.3f} correction {max(adj)-end:.3f} tail median {statistics.median(tail):.3f} us')
