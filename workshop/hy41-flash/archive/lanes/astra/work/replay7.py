"""Re-evaluate retained recipes on a new simulator. Never carry over times or outputs."""
from meter import card,cache,prefix,meter,Path,np,pairs
import contextlib,datetime,math
assert card.VERSION=='d6476e8ccf61'
old='1d40841b60917966'
for l,*_ in pairs:
 for c in range(3):
  # Packed input matrices only, identical model, routes, packing and address dump.
  for typ in ['gu','down']:
   suffix=f'.{l}.{c}.{typ}.npy';dest=cache/(prefix+suffix)
   if not dest.exists():dest.hardlink_to(cache/(old+suffix))
  with np.load(cache/f'{prefix}.{l}.{c}.npz') as r,np.load(cache/f'{old}.{l}.{c}.npz') as saved:
   for field in ('ids','q','o'):assert np.array_equal(r[field],saved[field]),(l,c,field)
print(card.VERSION,'baseline outputs equal all 21 cases',flush=True)
table=Path('CLIMB.tsv');rows=[line.split('\t') for line in table.read_text().splitlines()[1:]]
kept=[r[1] for r in rows if r[5]=='yes' and r[6]== '3d90b9a1ce3b']
ships=[r[1] for r in rows if r[2].startswith('isolate') and r[6]=='3d90b9a1ce3b']
assert len(ships)==3 and len(kept)==15
for tag,name in zip(('base','51','52','53'),['combo:base:base:base:base']+ships):
 with open('full7-'+tag+'.log','w') as err,contextlib.redirect_stderr(err): t=meter(name,True)
 print('FULL',tag,t,flush=True)
best=math.inf
for name in ['combo:base:base:base:base']+kept+ships:
 with open('replay7-'+name+'.log','w') as err,contextlib.redirect_stderr(err):t=meter(name)
 keep=t<best-0.0005
 if keep:best=t
 print(name,round(t,3),keep,flush=True)
 if any(r[1]==name and r[6]==card.VERSION for r in rows):continue
 with table.open('a') as h:print(datetime.datetime.now().strftime('%m-%d %H:%M:%S'),name,'retest after barrier simulator correction',f'{t:.3f}','equal','yes' if keep else 'no',card.VERSION,sep='\t',file=h)
