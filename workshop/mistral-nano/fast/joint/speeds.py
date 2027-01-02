"""Credit committed visible tokens only, count the first separately; report both clocks."""
from pathlib import Path
from statistics import median
import csv,collections,json,sys
w=Path(sys.argv[1])
g=json.loads((w/'wave.json').read_text())
d=json.loads((w/'turns.json').read_text())
rr=collections.defaultdict(list);kphys=collections.defaultdict(collections.Counter)
def kernel(l):return 255000/((l['verify_ms']+l['draft_ms'])*l['rounds'])
def records():
 for a in d['runs']:
  if a['role'] in ('noise0','noise1'):continue
  key=a['stop'],a['c'],a['spec']
  perchat=[]
  for i,l in enumerate(a['lanes']):
   assert l['visible']==l['generated']==256
   assert l['rounds']+l['accepted']==255
   assert l['wall_ms']+.01>=(l['verify_ms']+l['draft_ms'])*l['rounds']
   active=kernel(l)
   perchat.append(active)
   kphys[key].update(dict(enumerate(a['mtp_proposed'][i])))
   yield [*key,a['name'],a['role'],i,l['visible'],l['rounds'],l['drafted'],l['accepted'],l['tokens_round'],l['verify_ms'],l['draft_ms'],l['host_ms'],l['wall_ms'],active,l['tokens_s'],a['pause']]
  rr[(*key,a['name'])].append(dict(active=median(perchat),wall=a['tokens_s'],min_a=min(perchat),min_w=a['slowest'],pause=a['pause'],rate=a['tokens_round'],draft=a['draft_ms']))
with (w/'Clocks.csv').open('w')as f:
 wr=csv.writer(f);wr.writerow('context concurrency variant task order lane visible rounds drafted accepted committed_per_round verify_ms_round draft_ms_round host_and_wait_ms_round wall_ms kernel_tps wall_tps whole_arm_cooling_ms'.split())
 wr.writerows(records())
with (w/'Scoreboard.md').open('w')as f:
 def emit(*values):print('|',' | '.join(map(str,values)),'|',file=f)
 print('# Q8 joint measurements\n\nMEASURED. One shared document. Each cell gives prose, code and edits. The first of 256 visible tokens is excluded. Each run takes the median across chats and then both orders are combined by median. Separate control noise runs are excluded. † marks an arm with a cooling pause, which can include prompt processing.\n\nKernel speed is 255 divided by the recorded verification, drafting and commit seconds together. Wall speed also includes host work and cooling after the first token. The hardware guard remained enabled for both clocks. Four chats at 1M use a shared document and private 1,024-position tails for this test only.\n',file=f)
 def fmt(s,c,a,k):
  parts=[]
  for task in ('prose','code','edit'):
   x=rr[s,c,a,task]
   if not x:parts.append('—');continue
   v=(min if k.startswith('min') else median)(z[k]for z in x)
   parts.append(f'{v:.1f}'+('†'if k=='wall'and any(z['pause']for z in x)else ''))
  return ' / '.join(parts)
 for j,(aa,ww) in enumerate([('active','wall'),('min_a','min_w')]):
  print('## '+('Median' if not j else 'Slowest measured chat')+' visible tokens per second\n',file=f)
  emit('C','Arm','8K kernel','8K wall','1M kernel','1M wall');emit(*(['---']*6))
  for c in (1,2,4):
   for a in ['raw',g['base']]+g['specs']:
    emit(c,a,*[fmt(s,c,a,k)for s in (8192,1047552)for k in (aa,ww)])
  print(file=f)
 print('## Actual verification depths\n\nThese are per-chat counts for the proposals actually sent to verification. They include suffix continuations. A 12-token copy is verified in pieces. The separate [neural depth report](Depth.md) gives K0 through K7 before allocation.\n',file=f)
 emit('Prefix','C','Arm','K0 · 1 · 2 · 3 · 4 · 5');emit(*(['---']*4))
 for key,h in sorted(kphys.items()):
  if key[2]=='raw':continue
  emit(*key,' · '.join(str(h[i])for i in range(6)))
 print('\n[All timings by chat](Clocks.csv) · [Kernels by width](MRI.md) · [Draft comparisons, quality, recall and required tokens per round](MEASURED.md) · [Acceptance by task](Rates.md)\n',file=f)
