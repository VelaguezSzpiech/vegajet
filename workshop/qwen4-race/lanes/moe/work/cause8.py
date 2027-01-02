# Table 2: critical path under width swaps. Change only expert time; launch,
# router, mixer and attention exchange counted as observed in the trace.
import collections,statistics
from pathlib import Path
lines=Path('/srv/dev/projects/qwen4-race/swarm/log/table2.log').read_text().splitlines()
for m,stamp,step in [(30,1.129,23.025),(16,.963,14.949)]:
 d=collections.defaultdict(lambda:[0.,0.,0.]);groups=collections.defaultdict(lambda:[0.,0.,0.]);rankwidth=[5,6,5]
 for line in lines:
  if not line.startswith('MRI ') or not line.endswith(f'case={m}x1'):continue
  kv=dict(s.split('=',1) for s in line.split()[1:]);stage,k=kv['part'].split(':'); k=k[6:]
  if stage not in ['moe','site_moe']:continue
  l=int(kv['layer']);i=int(kv['card']);val=float(kv['us'])-float(kv['launches'])*stamp
  d[l,k][i]+=val;groups[k][i]+=int(kv['groups'])
  if stage=='moe':d[l,'ALL'][i]+=val
  if k.startswith('stride_up'):d[l,'UP'][i]+=val
  if '_dn' in k:d[l,'DN'][i]+=val
  if 'mix_late' in k or k=='moe8_quant' or k.startswith('stride_up'):d[l,'EXPORT_UP'][i]+=val
 print('M',m)
 def midpoint(a):return (a[0]+a[2])/2
 for k in sorted({k for _,k in d}):
  rows=[r for (l,name),r in d.items() if name==k];times=list(map(sum,zip(*rows)))
  if not all(times):continue
  ratio=times[1]/midpoint(times);print('%20s layers %2d groups %5d/%5d/%5d us %7.1f/%7.1f/%7.1f vs peers %.4f gap %.1f'%(k,len(rows),*groups[k],*times,ratio,times[1]-midpoint(times)))
  if k=='UP' or k.startswith('stride_up'):
   norm=[r[1]/midpoint(r)*5/6 for r in rows];print('  normalized time per block: aggregate %.4f median %.4f min %.4f max %.4f'%(ratio*5/6,statistics.median(norm),min(norm),max(norm)))
 def cost(l,b):
  delta=sum(d[l,k][1]-midpoint(d[l,k]) for k in ['UP','DN'])
  return max(v+(b[i]-rankwidth[i])*delta for i,v in enumerate(d[l,'ALL']))
 def total(b):return sum(cost(l,b) for l in range(40))
 base=total(rankwidth)
 for b in [(5,6,5),(6,5,5),(5,5,6),(16/3,)*3]:print('DERIVED',b,'delta %.1f us step %.4f ms'%(total(b)-base,step+(total(b)-base)*.001))
 # Optimistic bound when every local distribution can vary continuously:
 # preserve sum of all phase times, reduce max to mean on each layer.
 opt=sum(sum(d[l,'ALL'])/3 for l in range(40));print('optimistic no-overhead bound %.1f us'%(base-opt))
