# MRIs expose elapsed time and groups, not accelerator performance counters.
# Derive requested byte bounds separately; never treat these as card counters.
from pathlib import Path
import json,collections,math,statistics
p=Path('/srv/dev/projects/qwen4-race/swarm/log/table3.log')
lines=p.read_text().splitlines();idx=Path('idx').read_bytes()
def counts(m,l):
 c=collections.Counter(idx[l*512:l*512+m*8]);return len(c),sum((n+7)//8 for n in c.values())
def corr(xs,ys):
 mx=statistics.mean(xs);my=statistics.mean(ys)
 return sum((x-mx)*(y-my) for x,y in zip(xs,ys))/math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
def traffic(m,l,ff):
 u,t=counts(m,l);shared=(m+7)//8;w=ff*2048*2*20//32;sw=ff*2048*2*34//32
 # up loads 2048 q + 64 scale f32 + 64 packed sums (not shared), per FF/8 block
 return [u*w+sw,t*w+shared*sw,ff//8*m*(8*2560+2304),m*9*ff*4]
for m,stamp in [(30,1.172),(16,1.043)]:
 data=collections.defaultdict(dict);grids={}
 for l in lines:
  if not (l.startswith('MRI ') and l.endswith(f'case={m}x1') and 'part=moe:vj_q4_stream_up4 ' in l):continue
  kv=dict(s.split('=',1) for s in l.split()[1:]);i=int(kv['card']);data[i][int(kv['layer'])]=float(kv['us'])-stamp;grids[i]=int(kv['groups'])
 for card,times in sorted(data.items()):
  ff=[160,192,160][card];ls=sorted(times);assert len(ls)==24
  ys=[times[l] for l in ls];avg=statistics.mean(ys);lo,req,act,out=traffic(m,13,ff)
  print('MEASURED',m,'card',card,'grid',grids[card],'sum %.1f mean %.2f min %.2f max %.2f layer13 %.2f'%(sum(ys),avg,min(ys),max(ys),times[13]))
  print('DERIVED cpu layer13 unique/task weight MB %.3f/%.3f x MB %.3f stores %.3f proxy GB/s %.0f-%.0f'%(lo*1e-6,req*1e-6,act*1e-6,out*1e-6,lo/avg/1e3,req/avg/1e3))
  print('DERIVED cpu T8 vs measured us r=%.3f; mean T8 %.2f'%(corr([counts(m,l)[1] for l in ls],ys),statistics.mean(counts(m,l)[1] for l in ls)))
for p in sorted(Path('.').glob('*.jsonl')):
 if not p.name.startswith(('native.','pressure.')):continue
 if not p.with_suffix('.json').exists():continue
 meta=json.loads(p.with_suffix('.json').read_text());log=p.with_suffix('.log').read_text()
 if 'FF192 F13' in log:continue
 assert 'BIT EXACT PASS' in log and 'TIME INVALID' not in log and not meta['failed'] and not meta['warnings'] and meta['model']=='d6476e8ccf61'
 for line in p.read_text().splitlines():
  d=json.loads(line);name=d.get('name','')
  if 'up4' not in name:continue
  us=d['us'];cyc=us*1725
  busy=[d['alu']*1.06/60/1725,d['lds']/60/1725,d['ta']/60/1725,d['dram_b']/966000]
  print('SIM',p.stem,name,'us %.2f busy_us(ALU/LDS/TA/HBM)'%us,*(round(x,2)for x in busy),'MB(L1/L2/HBM)',*(round(d[k]*1e-6,3)for k in ('l1_b','l2_b','dram_b')),'stall cycles/wave',*(round(d[k]/(d['groups']*d.get('block',[512])[0]/64),1) for k in ('stall_mem','stall_lds')))
