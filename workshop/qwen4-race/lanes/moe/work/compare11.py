# Restrict comparison to the exact kernels; hardware values mean all 40 profiled steps, simulator samples two real steps per format stratum.
import json,sys,collections
from pathlib import Path
D=Path('plans11')
for m in (30,16):
 stats=collections.defaultdict(float);count=collections.Counter();meas=collections.Counter()
 for a in range(2):
  for line in (D/f'timing{a}.{m}.tsv').read_text().splitlines():
   l,k,u0,u1,u2=line.split();col=k.split('_')[-1]
   if col not in ('up4','up5','dn5','dn6'):continue
   meas[a,col]+=float(u1)
 for line in (D/f'cases{m}.txt').read_text().splitlines():
  _,l,i,n,t,u,mx=map(int,line.split());tag=D/f'replay.{m}.{l}.{i}';s=Path(str(tag)+'.json')
  if not s.exists():continue
  meta=json.loads(s.read_text());log=Path(str(tag)+'.log').read_text();assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in log and 'TIME INVALID' not in log and meta['model']=='d6476e8ccf61'
  for line in Path(str(tag)+'.jsonl').read_text().splitlines():
   d=json.loads(line);name=d['name'];col=name.split('_')[-1];a=int('pair16' in name)
   if not name.startswith('vj_q4_') or col not in ('up4','up5','dn5','dn6'):continue
   count[a,col]+=n
   for k in ('alu','us','lds','ta','dram_b','l2_b','l1_b','stall_mem'):stats[a,col,k]+=d[k]*n
 if sum(count.values())!=160:continue
 for col in ('up4','up5','dn5','dn6'):
  for a in range(2):
   n=count[a,col];act=meas[a,col];get=lambda k:stats[a,col,k]/n
   print(m,'pair' if a else 'base',col,'MEASURED %.2f FORECAST %.2f error %+.1f%% per launch; busy us ALU/LDS/TA/HBM %.2f %.2f %.2f %.2f L1/L2/HBM MB %.2f %.2f %.2f'%(act/n,get('us'),100*(get('us')*n/act-1),get('alu')*1.06/60/1725,get('lds')/60/1725,get('ta')/60/1725,get('dram_b')/966000,get('l1_b')/1e6,get('l2_b')/1e6,get('dram_b')/1e6))
  print('delta us/step MEASURED %+.1f FORECAST %+.1f'%(meas[1,col]-meas[0,col],stats[1,col,'us']-stats[0,col,'us']))
