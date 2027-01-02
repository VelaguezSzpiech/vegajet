"""Read only route IDs from real archives. No prompts, hidden states or tokens exported."""
from pathlib import Path
import collections, json,torch
root=Path('/srv/dev-bulk/vj-ds41-swarm/s3_lanes_hi/s3_astra_hi_reap_real_saliency/real')
x=[]
for i in range(3):
 a=torch.load(root/f'b{i}.pt',map_location='cpu',weights_only=True,mmap=True)['ids'].tolist()
 data=json.loads((root/f'layer_0{i}.json').read_text())
 for name,part in [('fit',a[:1280]),('test',a[1280:])]:
  c=collections.Counter(e for row in part for e in row)
  assert [c[j] for j in range(384)]==data[name]['counts']
 x.append(a)
w=json.loads((root/'windows.json').read_text())
assert w['length']==128 and [r['split'] for r in w['windows']]==['fit']*10+['test']*5
print('MEASURED confirmed ids against all fit/test counts; 3 layers. DERIVED cost extrapolations.')
B=7478784
for h in (70.2,73.3640625,75.1,76,78.4,80.4):
 n=round(h/(114874122240/2**30)*384)
 def rank(rows):
  c=collections.Counter(e for row in rows for e in row)
  return sorted(range(384),key=lambda j:-c[j])
 ranking=[rank(t[:1280]) for t in x]
 print('GiB',h,'hot',n)
 for m in (1,2,3,4,5,6):
  misses=us=0
  for l,t in enumerate(x):
   hot=set(ranking[l][:n]); tested=0
   for start in range(1280,1920,128):
    for i in range(start,start+129-m):
     cold=set(e for row in t[i:i+m] for e in row)-hot
     a=sum(e%2==0 for e in cold); b=len(cold)-a
     misses+=a+b; tested+=1
     us+=max((4*a+3*b)/14.06,(2*a+2*b)/7.16,(3*a+4*b)/14.07)*B/9000
  scale=40/(tested*3); cost=us*scale
  print('M',m,'miss/layer',round(misses/(tested*3),5),'MB',round(misses*scale*B/1e6,2),'us',round(cost,2))
  if m==6:
   for A,dr in ((4.011,5370),(3.8,5370),(3.185,3000)):
    print('DERIVED',A,'committed us',round((cost+dr+20300)/A,2))
 # Simulate cold-only chat loans. No hot demotion. ~2GiB across 40 layers -> 7 per layer.
 out=collections.Counter()
 for l,t in enumerate(x):
  for start in range(1280,1920,128):
   hot=set(ranking[l][:n]); tail=ranking[l][n:n+7]
   fixed=set(tail); lru=collections.OrderedDict.fromkeys(reversed(tail))
   dom=w['windows'][start//128]['domain']
   domfit=[row for wi,win in enumerate(w['windows'][:10]) if win['domain']==dom for row in t[128*wi:128*wi+128]]
   regional=set([e for e in rank(domfit) if e not in hot][:7])
   for row in t[start:start+128]:
    for e in row:
     if e in hot:continue
     out['none']+=1;out['fixed']+=e not in fixed;out['domain']+=e not in regional;out['rolling']+=e not in lru
     if e not in lru:lru.popitem(last=False);lru[e]=0
     lru.move_to_end(e)
 print('MEASURED raw cold references with 7 extra/layer, no regular slots',dict(out))
