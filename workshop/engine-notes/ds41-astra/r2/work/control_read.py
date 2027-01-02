"""Describe identical-control repeatability; no candidate acceptance or speed claim."""
from pathlib import Path
import collections as C,json,re,statistics as S,sys
log=Path(sys.argv[1]).read_text();out={'exact': 'comparison PASS' in log and not re.search(r'\bFAIL\b|\bFATAL\b',log),'raw':[],'traces':[]}
raw={}
for m,p,a,vs in re.findall(r'^RAW ARM m=(\d+) pos=(\d+) arm=(\d+) opt=\S+([\d. ]+)$',log,re.M):raw[int(p),int(m),int(a)]=list(map(float,vs.split()))
for p in sorted({p for p,m,a in raw}):
 a,b=raw[p,1,0],raw[p,1,1];assert len(a)==len(b)>=20
 d=[x-y for x,y in zip(a,b)]
 out['raw'].append(dict(position=p,pairs=len(d),arm0_median_ms=S.median(a),arm1_median_ms=S.median(b),paired_median_ms=S.median(d),paired_range_ms=[min(d),max(d)],arm1_first_median_ms=S.median(d[::2]),arm0_first_median_ms=S.median(d[1::2]),control_within_030_ms=abs(S.median(d))<=.3))
for f in sys.argv[2:]:
 steps={};cur=None
 for line in Path(f).read_text().splitlines():
  t=line.split('\t')
  if t[0]=='M':
   key=int(t[1]),int(t[2]);assert key[1]==1
   if t[3]=='begin':assert key not in steps;steps[key]={'marks':{},'packets':C.defaultdict(list),'clocks':set()};cur=key
   assert key==cur
   steps[key]['marks'][t[3]]=int(t[4])
  elif t[0]=='C':steps[cur]['clocks'].add(int(t[2]))
  elif t[0]=='P':steps[cur]['packets'][int(t[2])].append((t[4],int(t[10])/25.,int(t[11])/25.))
  else:raise ValueError(t[0])
 assert len(steps)==16
 rows=[];names=C.defaultdict(list);counts=C.defaultdict(list)
 for (rep,m),s in steps.items():
  assert s['clocks']=={0,1,2} and set(s['packets'])=={0,1,2}
  arm=rep//1000;assert arm in (0,1)
  for card,ps in s['packets'].items():
   sums=C.Counter();cnt=C.Counter();busy=0;last=None;gap=0
   for name,start,end in sorted(ps,key=lambda x:x[1]):
    if name=='BARRIER':continue
    assert end>=start
    sums[name]+=end-start;cnt[name]+=1
    if last is None:busy+=end-start;last=end
    else:gap+=max(0,start-last);busy+=max(0,end-max(start,last));last=max(last,end)
   rows.append(dict(rep=rep,arm=arm,card=card,step_us=(s['marks']['end']-s['marks']['begin'])/1000,busy_union_us=busy,queue_gap_us=gap))
   for name,u in sums.items():names[card,name,arm].append(u);counts[card,name,arm].append(cnt[name])
 changes=[]
 for card,name,arm in names:
  if arm:continue
  x=names[card,name,0];y=names.get((card,name,1),[0]*8)
  changes.append(dict(card=card,kernel=name,arm0_us=S.median(x),arm1_us=S.median(y),arm1_minus_arm0_us=S.median(y)-S.median(x),counts0=counts[card,name,0],counts1=counts.get((card,name,1),[])))
 out['traces'].append(dict(file=f,steps=len(steps),summary=[dict(arm=a,card=c,**{k:S.median(z[k] for z in rows if z['arm']==a and z['card']==c) for k in ('step_us','busy_union_us','queue_gap_us')}) for a in (0,1) for c in (0,1,2)],largest_packet_sum_changes=sorted(changes,key=lambda x:abs(x['arm1_minus_arm0_us']),reverse=True)[:20]))
out['caveat']='MEASURED packet durations; packet sums are not critical-path savings. All eight traced samples retained; untraced pairs use fixed0.30ms diagnostic threshold, not promotion.'
print(json.dumps(out,indent=2))
