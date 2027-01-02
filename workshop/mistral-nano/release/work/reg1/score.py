import sys
from statistics import median,mean
import json
from collections import defaultdict,Counter
name=sys.argv[1]
res=defaultdict(list);parts=defaultdict(list)
case=None
for line in open(name+'.log'):
 if line.startswith('CASE '):case=tuple(map(int,line.split()[1:]))
 if line.startswith('row probe'):case=None
 if case and line.startswith('PART '):
    _,p,m,ms,*ops=line.split()
    c=Counter()
    for op in ops:
       k,t=op.split('=');k=k.split('/')[0]
       label='dense' if 'gemv' in k or k in ('direct','ep','merge64','wave64','norm64','pure5') else 'MoE' if any(s in k for s in ('stage','router','down_mix')) else 'AR' if 'ar_mix' in k or 'up_lat' in k else 'other'
       c[label]+=float(t)*.001
    parts[case].append((p,int(m),float(ms),c))
 if case and line.startswith('VJ_M5N_RESULT '):res[case].append(json.loads(line.split(' ',1)[1]))
for case,v in list(res.items()):
 n,k=case
 ref={r['id']:r['ids'] for r in res[n,0]}
 steps=sum(sum(r['k_hist'])for r in v)
 draft=sum(x[2]for x in parts[case] if x[0]=='D')*n/steps
 p=[x for x in parts[case] if x[0]=='V'][1:]
 matches=sum(sum(a==b for a,b in zip(ref[r['id']],r['ids'])) for r in v)
 print(n,k,len(v),matches,*[round(x,3)for x in [median(63000/r['decode_ms']for r in v),63*len(v)/steps,draft,mean(x[1] for x in p),mean(x[2] for x in p),median(r['prefill_ms'] for r in v)]],*[round(mean(x[3][y]for x in p if x[1]==max(t[1]for t in p)),3) for y in ('dense','MoE','AR')] if k in (8,9,10) else [])
a=list(map(json.loads,open(name+'.jsonl')))
print('VRAM',max(max(x[1]) for x in a),[max(max(y[i]for y in x[2].values())for x in a)for i in [0,1]])
