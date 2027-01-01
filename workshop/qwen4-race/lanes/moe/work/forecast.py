import re,sys
for M in [16,30]:
 times={}
 for fmt in [4,5]:
  path=(sys.argv[1] if len(sys.argv)>1 else 'sim')+str(M)+'.'+str(fmt)
  text=open(path).read(); assert 'BIT EXACT PASS' in text,path
  for line in text.splitlines():
   if not line.startswith('vj_q4_'):continue
   name,gr,runs,t=line.split()[:4]
   times[name]=float(t)
 def calc(prefix):
  old=prefix=='old'
  up=sum(n*times[f'vj_q4_prefill_up_q{k}k' if old else f'vj_q4_moe8_up{k}'] for k,n in [(4,24),(5,16)])
  dn=sum(n*times[f'vj_q4_moe_dn_grp_f32_q{k}k_q8' if old else f'vj_q4_moe8_dn{k}'] for k,n in [(5,16),(6,24)])
  plan=40*times['vj_q4_moe_plan' if old else 'vj_q4_plan8']
  print('FORECAST',M,prefix,'up %.1f down %.1f plan %.1f total %.1f'%(up,dn,plan,up+dn+plan));return up+dn+plan
 print('delta',round(calc('new')-calc('old'),1))
