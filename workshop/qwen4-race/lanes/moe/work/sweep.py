from pathlib import Path
# use simulator units per layer, project by the actual format distribution
for m in (30,16):
 stats={}
 for typ,fmts in [('pre',(5,6)),('epi',(4,5))]:
  for f in fmts:
   p=Path(f'{typ}{m}.{f}')
   if not p.exists() or 'BIT EXACT PASS' not in p.read_text(): continue
   t={s.split()[0].removeprefix('vj_q4_'):float(s.split()[3]) for s in p.read_text().splitlines() if s.startswith('vj_q4_')}
   if typ=='pre':
    v=[t[f'moe8_dn{f}']]+[t[f'pack8_{w}_dn{f}']+t['moe8_quant'] for w in [256,512]]
   else:
    v=[t[f'prefill_up_q{f}k'],t[f'moe8_up{f}'],t[f'epi_lds{f}'],t[f'epi_reg{f}']]
   print('FORECAST us/layer',m,typ,f,*[round(x,2) for x in v]);stats[(typ,f)]=v
  if all((typ,f) in stats for f in fmts):
   sums=[round(sum(x*(16 if f==5 else 24) for x,f in zip(xs,fmts)),2) for xs in zip(*(stats[typ,f] for f in fmts))];base=sums[int(typ=='epi')]
   print('FORECAST us/step',m,typ,'current 256 512' if typ=='pre' else 'cap4 current lds reg',sums,'delta vs cap8',[round(x-base,2) for x in sums])
