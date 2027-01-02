"""Actual MTP attempts and continuation count. Physical acceptance includes suffixes."""
import collections,re,json,sys
from pathlib import Path
w=Path(sys.argv[1])
wave=json.loads((w/'wave.json').read_text())
d=collections.defaultdict(lambda:[0]*10)
hit=collections.defaultdict(lambda:[0]*10)
src=(w.parent/(wave['name']+'.log')).open()
op=None
for l in src:
 if l.startswith('FAST_VARIANT '):_,role,arm,*_=l.split()
 if l.startswith('FAST_ARM '):
  _,op,task,ctx,c,dep,n,exact=l.split()
  key=int(ctx),int(c),arm
 if op!='decode' or role in ('noise0','noise1','raw'):continue
 if l.startswith('FAST_K '):
  values,carry=l.split('proposed=',1)[1].split(' continued=')
  vals=json.loads(values.lstrip('='))
  assert len(vals)==8
  z=d[key]
  for i,q in enumerate(vals):z[i]+=q
  z[8]+=int(carry);z[9]+=1
 if l.startswith('VJ_M5N_RESULT '):
  o=json.loads(l.split(' ',1)[1])
  for i,p in enumerate(o['tried']):hit[key][2*i]+=p
  for i,p in enumerate(o['hit']):hit[key][2*i+1]+=p
with (w/'Depth.md').open('w')as f:
 print('# Measured draft depths\n\nTotals across prose, code and edits for the two orders. The counters for the first five verified positions include suffix proposals. The K0–K7 counters cover neural proposals. An unchosen depth has no measured acceptance.\n',file=f)
 def line(*v):print('|',' | '.join(map(str,v)),'|',file=f)
 line('Prefix','C','Arm','Runs','K0 · 1 · 2 · 3 · 4 · 5 · 6 · 7','Carry','Hits / tried by depth 1–5');line(*['---']*7)
 for k,x in sorted(d.items()):
  a=hit[k]
  line(*k,x[9],' · '.join(map(str,x[:8])),x[8],' · '.join(f'{v}/{u}'if u else '—'for u,v in zip(a[::2],a[1::2])))
