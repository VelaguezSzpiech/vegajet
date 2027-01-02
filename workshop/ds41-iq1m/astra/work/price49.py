import collections,json,pathlib
D=pathlib.Path('../../main/work/t26/split26');hot=[set() for _ in range(40)]
for line in (D/'use.place').read_text().splitlines():
 l,e,b,r=map(int,line.split())
 if r: hot[l].add(e)
for kind in ['code','prose']:
 routes=json.load(open(D/f'test-{kind}/after.json'))['routes'][:1152];assert len(routes)==1152
 for n in (12,):
  pairs=quads=rows=unions=cold=0;counts=collections.Counter();order=0
  for l in sorted(set(range(40))-{25,38,39}):
   for off in range(0,len(routes),64):
    tile=sorted(routes[off:off+64],key=lambda t:bool(set(t[l])-hot[l]))
    for i in range(0,64,n):
     group=tile[i:i+n];occ=collections.Counter(e for t in group for e in t[l]);counts.update(occ.values());rows+=sum(occ.values());unions+=len(occ);cold+=sum(1 for e in occ if e not in hot[l]);pairs+=sum(x//2 for x in occ.values());quads+=sum(x//4 for x in occ.values())
  print(kind,n,'distinct',round(unions/rows,4),'cold',round(cold/rows,4),'pair_share',round(pairs*2/rows,4),'quad_share',round(quads*4/rows,4),'max_reuse',max(counts))
