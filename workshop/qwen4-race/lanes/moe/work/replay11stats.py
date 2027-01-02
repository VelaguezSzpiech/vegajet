from pathlib import Path
import sys,json,collections
D=Path(sys.argv[1]) if len(sys.argv)>1 else Path('plans11')
for m in (30,16):
 tasks=D/f'cases{m}.txt'
 if not tasks.exists():continue
 totals=collections.defaultdict(float);count=0
 for line in tasks.read_text().splitlines():
  _,l,i,n,t,u,mx=map(int,line.split());tag=D/f'replay.{m}.{l}.{i}';s=Path(str(tag)+'.json')
  if not s.exists():continue
  meta=json.loads(s.read_text());log=Path(str(tag)+'.log').read_text()
  assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in log and 'TIME INVALID' not in log and meta['model']=='d6476e8ccf61'
  data={d['name'].removeprefix('vj_q4_'):d for d in map(json.loads,Path(str(tag)+'.jsonl').read_text().splitlines())}
  up='up4' if l<24 else 'up5';dn='dn5' if l<16 else 'dn6'
  names=['stream_'+up,'pair_old_'+up,'stream_sorted_'+up,'pair16_'+up,'stride_dn5' if l<16 else 'stream_dn6','pair16_'+dn]
  print('FORECAST',m,'layer',l,'sample',i,'T8',t,'U',u,'us:',*[round(data[k]['us'],2)for k in names])
  for j,k in enumerate(names):
   for metric in ['us','dram_b','l2_b','alu','stall_mem']:totals[j,metric]+=n*data[k][metric]
  count+=n
 if count==40:
  print('weighted projections us/step, MB/step rank 1')
  for j,label in enumerate(['stream','pair_old_order','stream_reordered','pair_reordered','down','down_reordered']):
   print(label, 'us %.1f HBM %.1f L2 %.1f ALU_busy %.1f stall_mem %.1fMcycles'%(totals[j,'us'],totals[j,'dram_b']/1e6,totals[j,'l2_b']/1e6,totals[j,'alu']*1.06/60/1725,totals[j,'stall_mem']/1e6))
  print('up+down',round(totals[0,'us']+totals[4,'us'],1),'->',round(totals[3,'us']+totals[5,'us'],1))
