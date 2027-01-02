#!/usr/bin/env python3
"""One legal substitution per step, always relative to the best fixed-rank schedule."""
from meter import meter,card
from pathlib import Path
import datetime,contextlib,math,sys
order=['16','22','22_18','18','21','23'];table=Path('CLIMB.tsv')
def state():
 best=math.inf; choice=['base']*6;seen=set();loss=0;suffix=''
 for line in table.read_text().splitlines()[1:]:
  _,name,_,us,bits,keep,*version=line.split('\t')
  if version!=[card.VERSION]:continue
  seen.add(name)
  if keep=='yes' and float(us)<best:
   best=float(us);loss=0
   if name.startswith('combo:'):
    _,gu,*down=name.split(':');choice=gu.split(',');suffix=''.join(':'+d for d in down)
    if len(choice)==1:choice*=6
  elif name.startswith('combo:'):loss+=1
 return best,choice,seen,loss,suffix
for task in sys.argv[1:]:
 v,f=task.split('/');best,pick,seen,loss,suffix=state();assert math.isfinite(best), 'replay baseline and keepers first';pick[order.index(f)]=v
 name='combo:'+','.join(pick)+suffix
 if name in seen:continue
 print('start',task,name,'previous',best,'misses',loss,flush=True)
 try:
  with open('meter-'+name+'.log','w') as err,contextlib.redirect_stderr(err):x=meter(name)
  assert math.isfinite(x) and x>0
  keep=x<best-0.0005;bits='equal';value=f'{x:.3f}'
 except ValueError as exc:
  if 'bits differ' not in str(exc):raise
  keep=False;bits='differ';value='NA'
 with table.open('a') as h:print(datetime.datetime.now().strftime('%m-%d %H:%M:%S'),name,f'change GU {f} to {v}',value,bits,'yes' if keep else 'no',card.VERSION,sep='\t',file=h)
 print(task,value,'kept',keep,flush=True)
