"""One down replacement at a time after the GU sweep. Same ABI and grid."""
from meter import card,meter,Path,sys
from datetime import datetime
import contextlib,math
assert 'PASS 9' in Path('gate7.log').read_text()
ledger=Path('CLIMB.tsv');history=[r.split('\t') for r in ledger.read_text().splitlines()[1:] if r.endswith('\t'+card.VERSION)]
seen={r[1] for r in history}
best,name=min((float(r[3]),r[1]) for r in history if r[5]=='yes' and r[4]=='equal')
assert name.startswith('combo:')
gu=name.split(':')[1];down=name.split(':')[2:] or ['768_la','768_l','768_s']
for spec in sys.argv[1:]:
 v,f=spec.split('/');trial=down.copy();trial[['18','21','23'].index(f)]=v
 label='combo:'+gu+':'+':'.join(trial)
 if label in seen:continue
 print('start',spec,label,best,flush=True)
 with open('meter-'+label+'.log','w') as err,contextlib.redirect_stderr(err):
  try:
   t=meter(label);assert math.isfinite(t) and t>0
   keep=t<best-.0005;bits='equal';value=f'{t:.3f}'
  except ValueError as exc:
   if 'bits differ' not in str(exc):raise
   keep=False;bits='differ';value='NA'
 if keep:best=t;down=trial
 seen.add(label)
 with ledger.open('a') as h:print(datetime.now().strftime('%m-%d %H:%M:%S'),label,f'change down {f} to {v}',value,bits,'yes' if keep else 'no',card.VERSION,sep='\t',file=h)
 print(spec,value,bits,keep,flush=True)
