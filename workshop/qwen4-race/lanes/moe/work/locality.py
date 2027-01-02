# Approximate lower bound on re-read traffic at shard width 192. Cache only expert planes,
# fully associative LRU, no perturbation by hidden traffic. Task order models pick-index issue.
import csv,collections
from pathlib import Path
idx=Path('idx').read_bytes()
tr=list(csv.DictReader(open('/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv')))
formats=collections.defaultdict(list)
for r in tr:
 if r['context']=='118K' and r['chats']=='30' and r['drafts']=='0' and r['card']=='1' and r['part'].startswith('experts'):formats[int(r['layer'])].append(r['kernel'])
def traffic(seq,budget,weights):
 c=collections.OrderedDict();total=0
 for e in seq:
  if e in c:c.move_to_end(e);continue
  total+=weights[e]; c[e]=weights[e]
  while sum(c.values())>budget:c.popitem(last=False)
 return total
for m in [16,30]:
 for budget in [2<<20,4<<20]:
  costs=[0]*4
  for l in range(40):
   p=idx[512*l:512*l+8*m];cnt=collections.Counter();seq=[]
   for e in p:
    if cnt[e]%8==0:seq.append(e)
    cnt[e]+=1
   seq+=[256]*((m+7)//8)
   names=' '.join(formats[l]);b=192*2048//32
   for regular,shared in [(b*(40 if 'up_q4k' in names else 48),b*68),(b*(28 if 'q6k' in names else 24),b*34)]:
    weights=[regular]*256+[shared]
    for i,order in enumerate([seq,seq,sorted(seq),list(dict.fromkeys(seq))]):costs[i]+=traffic(order,0 if i==0 else budget,weights)
  print('rows',m,'L2 MiB',budget>>20,'DERIVED weight floor us: no cache / planner order / sorted / once',*(round(n/842000,1) for n in costs),'sort opportunity',round((costs[1]-costs[2])/842000,1))
