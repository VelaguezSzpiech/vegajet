from pathlib import Path
for ratio in (3,2):
 for m in (30,16):
  records=[]
  for fmt in (4,5):
   p=Path(f'stride{ratio}.{m}.{fmt}')
   if not p.exists() or 'BIT EXACT PASS' not in p.read_text(): continue
   t={s.split()[0].removeprefix('vj_q4_'):float(s.split()[3]) for s in p.read_text().splitlines() if s.startswith(('vj_q4_','ideal_','stride_'))}
   for trial in [False,True]:
    up=t[f'stride_up{fmt}' if trial else f'epi_lds{fmt}']
    dn=t['stride_dn5' if trial and fmt==4 else f'pack8_256_dn{fmt+1}']
    rest=t['plan8']+t['moe8_quant']+t['moe_reduce']
    records.append((trial,(24 if fmt==4 else 16)*up,(16 if fmt==4 else 24)*dn,20*rest))
  if len(records)!=4: continue
  for a in [False,True]:
   parts=[sum(s[i] for s in records if s[0]==a) for i in range(1,4)]
   if not a:base=sum(parts)
   print('FORECAST',m,ratio if a else 'tile','up %.1f down %.1f plan/quant/reduce %.1f total %.1f delta %+.1f'%(*parts,sum(parts),sum(parts)-base))
