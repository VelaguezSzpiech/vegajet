from pathlib import Path
for prefix in ['grid','once']:
 for m in [30,16]:
  stats=[]
  for fmt in [4,5]:
   p=Path(f'{prefix}{m}.{fmt}')
   if not p.exists() or 'BIT EXACT PASS' not in p.read_text(): continue
   t={s.split()[0].removeprefix('vj_q4_'):float(s.split()[3]) for s in p.read_text().splitlines() if s.startswith(('vj_q4_','ideal_','all_','plan_all'))}
   for trial in [False,True]:
    label='ideal' if prefix=='grid' else 'all'
    up=t[f'{label}_up{fmt}' if trial else f'epi_lds{fmt}']
    dn=t[f'{label}_dn{fmt+1}' if trial else f'pack8_256_dn{fmt+1}']
    rest=t['plan_all' if trial and prefix=='once' else 'plan8']+t['moe8_quant']+t['moe_reduce']
    stats.append((trial,(24 if fmt==4 else 16)*up,(16 if fmt==4 else 24)*dn,20*rest))
  if len(stats)!=4:continue
  for a in [False,True]:
   parts=[sum(s[i] for s in stats if s[0]==a) for i in range(1,4)]
   if not a:base=sum(parts)
   print('FORECAST',m,prefix if a else 'tile','up %.1f down %.1f plan/quant/reduce %.1f total %.1f delta %+.1f'%(*parts,sum(parts),sum(parts)-base))
