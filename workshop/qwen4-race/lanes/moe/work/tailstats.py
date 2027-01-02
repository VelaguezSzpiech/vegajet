import sys
for m in (30,16):
 for mode in ('dpp','tail'):
  t={}
  for fmt in [4,5]:
   path=f'{mode}{m}.{fmt}'
   text=open(path).read(); assert 'BIT EXACT PASS' in text,path
   for line in text.splitlines():
    if line.startswith('vj_q4_'):
     name,gr,runs,time=line.split()[:4];t[name[6:]]=float(time)
  for cap in [4,8]:
   up=sum(n*t[f'prefill_up_q{k}k' if cap==4 else f'moe8_up{k}'] for k,n in [(4,24),(5,16)])
   dn=sum(n*t[f'moe_dn_grp_f32_q{k}k_q8' if cap==4 else f'moe8_dn{k}'] for k,n in [(5,16),(6,24)])
   plan=40*t['moe_plan' if cap==4 else 'plan8']
   overhead=40*(t['moe_reduce'] if mode=='dpp' else t['reduce_tail']+t['moe_tail'])
   total=up+dn+plan+overhead
   if mode=='dpp' and cap==4:base=total
   print('FORECAST',m,mode,cap,'up %.1f down %.1f plan %.1f overhead %.1f total %.1f vs base %+.1f'%(up,dn,plan,overhead,total,total-base))
