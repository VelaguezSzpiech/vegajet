#!/usr/bin/env python3
"""One CPU batch of prebuilt variants. Use the same meter as score.sh."""
import contextlib,datetime,math,sys
from pathlib import Path
from meter import meter,card
variants={'768':'current launch rebuilt unchanged control','384':'two blocks share one table','192':'pair experts inside reduction group','96':'four experts share reduction group','768_w':'acquire only on winning counter','192_w':'pair experts acquire on winner','768_s':'transpose dispatch for scalar reuse','192_s':'pair experts transpose scalar loads','768_l':'dedicate separate LDS exchange storage','768_a':'issue scalar loads before weights','768_la':'separate storage and early loads'}
variants.update({'g2':'share table across two chunks','g3':'share table across three chunks','g6':'finish all chunks inside LDS'})
variants.update({'768_ws':'winner acquire plus strip reuse','768_wl':'winner acquire plus separate exchange','768_wa':'winner acquire plus early activations'})
variants.update({'g1_b':'request kernel argument fields together','g1_e':'request routing coefficient with id','g1_t':'schedule same tile chunks together','g1_be':'burst arguments plus early coefficient','g1_bt':'burst arguments plus aligned tiles','g1_bet':'burst coefficient and aligned tiles'})
variants.update({'mix:768_s:768_l:768_s':'use separate exchange for IQ3_S','mix:768_la:768_l:768_s':'also advance activations for IQ3_XXS'})
variants.update({'combo:base,base,base,base,g1_p,g1_bp:base:base:base':'isolate two GU codecs v51','combo:g1_p,g1_bp,base,base,g1_bp,g1_bp:base:base:base':'isolate four GU codecs v52'})
variants.update({'combo:g1_p,g1_bp,base,base,g1_bep,g1_bp:base:base:base':'early routing coefficient without down','combo:g1_p,g1_bp,base,g1_bp,g1_bep,g1_bp:base:base:base':'isolate five GU codecs v53','combo:g1_p,g1_bp,base,g1_bp,g1_bp,g1_bp:base:base:base':'add IQ3_XXS alone to v52'})
table=Path('CLIMB.tsv'); done={};best=math.inf
if not table.exists():table.write_text('time\tvariant\tchange\tus_step\tbits\tkept\tsimulator\n')
for l in table.read_text().splitlines()[1:]:
 _,n,_,x,b,k,version=l.split('\t')
 if version!=card.VERSION:continue
 done[n]=x
 if k=='yes':best=min(best,float(x))
for v in sys.argv[1:] or variants:
 if v in done: continue
 print('starting',v,flush=True)
 try:
  with open('meter-'+v+'.log','w') as err,contextlib.redirect_stderr(err):x=meter(v)
  assert math.isfinite(x) and x>0
  keep=x<best;best=min(best,x);bits='equal';value=f'{x:.3f}'
 except ValueError as exc:
  if 'bits differ' not in str(exc):raise
  keep=False;bits='differ';value='NA'
 with table.open('a') as f:print(datetime.datetime.now().strftime('%m-%d %H:%M:%S'),v,variants[v],value,bits,'yes' if keep else 'no',card.VERSION,sep='\t',file=f)
 print(v,value,best,flush=True)
