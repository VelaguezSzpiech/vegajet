from pathlib import Path
import collections,sys,re,statistics,json
D=Path(sys.argv[2]) if len(sys.argv)>2 else Path('plans11')
lines=Path(sys.argv[1]).read_text().splitlines();arm=0;rows=collections.defaultdict(list);plain={}
for l in lines:
 if l.startswith('SWITCH VJ_Q4_MOE_PAIR='):arm=int(l.endswith('=1'))
 if l.startswith('STEP chats=') and 'profiled' not in l:
  m=int(l.split()[1].split('=')[1]);plain[arm,m]=float(re.search(r'cards ([.0-9]+)',l)[1])*1000
 if not l.startswith('MRI '):continue
 kv=dict(s.split('=',1) for s in l.split()[1:]);stage,k=kv['part'].split(':');m=int(kv['case'].split('x')[0]);k=k[6:]
 seg='moe' if stage in ('moe','site_moe') else 'head' if stage=='head' else 'attn'
 rows[arm,m].append((int(kv['layer']),seg,k,int(kv['card']),float(kv['us']),float(kv['launches']),stage.startswith('site_')))
def build(k,stamp):
 work=collections.defaultdict(lambda:[0.,0.,0.]);part=collections.defaultdict(lambda:[0.,0.,0.]);card=collections.defaultdict(lambda:[0.,0.,0.]);critical=collections.Counter();cnt=collections.Counter()
 for l,s,name,c,t,n,ar in rows[k]:
  t=max(0,t-n*stamp);part[l,s,name][c]+=t;card[name][c]+=t
  if not ar:work[l,s][c]+=t
  if c==1:cnt[name]+=n
 for (l,s,name),v in part.items():critical[name]+=v[work[l,s].index(max(work[l,s]))]
 return sum(critical.values()),card,critical,work,cnt,part
for m in [30,16]:
 for arm in [0,1]:
  case=arm,m
  if case not in plain:continue
  lo,hi=-1,6
  for _ in range(24):
   x=(lo+hi)/2
   if build(case,x)[0]>plain[case]:lo=x
   else:hi=x
  total,card,crit,w,n,part=build(case,lo)
  print('MEASURED',m,'pair',arm,'card us',round(plain[case],1),'fitted stamp',round(lo,3),'bottleneck',collections.Counter(v.index(max(v))for (l,s),v in w.items()if s=='moe'))
  names=['pair16_up4','pair16_up5'] if arm else ['stream_up4','stream_up5']
  names+=['stride_dn5','stream_dn6','six_plan' if arm else 'plan8','moe8_quant','moe_reduce']
  print('critical us/step',round(sum(crit[k] for k in names),1))
  for name in names:print(name,*(round(x,2)for x in card[name]),'critical',round(crit[name],2),'avg rank1 us/launch',round(card[name][1]/n[name],2) if n[name] else '-')
  if D.exists():
   out=D/f'timing{arm}.{m}.tsv'
   with out.open('w') as f:
    for (l,s,name),v in sorted(part.items()):
     if s=='moe' and name in names:print(l,name,*v,sep='\t',file=f)
