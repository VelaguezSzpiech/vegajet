from pathlib import Path
for m in (30,16):
 stats=[]
 for fmt in [4,5]:
  p=Path(f'tile{m}.{fmt}')
  if not p.exists() or 'BIT EXACT PASS' not in p.read_text(): break
  t={s.split()[0].removeprefix('vj_q4_'):float(s.split()[3]) for s in p.read_text().splitlines() if s.startswith('vj_q4_')}
  d=fmt+1
  for arm,up,dn,plan,quant in [('cap4',f'prefill_up_q{fmt}k',f'moe_dn_grp_f32_q{d}k_q8','moe_plan',0),('cap8',f'moe8_up{fmt}',f'moe8_dn{d}','plan8',0),('tile',f'epi_lds{fmt}',f'pack8_256_dn{d}','plan8',t['moe8_quant'])]:
   stats.append((arm,(24 if fmt==4 else 16)*t[up],(16 if fmt==4 else 24)*t[dn],20*(t[plan]+t['moe_reduce']),20*quant))
 if len(stats)!=6: continue
 for a in ('cap4','cap8','tile'):
  parts=[sum(s[i] for s in stats if s[0]==a) for i in range(1,5)]
  print('FORECAST',m,a,'up %.1f down %.1f plan/reduce %.1f quant %.1f total %.1f'%(*parts,sum(parts)))
