from collections import defaultdict, Counter
from pathlib import Path
import csv
p=Path(__file__).resolve().parents[2]/'mri/1227'
def load(name):return csv.DictReader(open(p/f'{name}.csv'))
data=defaultdict(Counter); calls=defaultdict(Counter); groups=defaultdict(set)
for r in load('passes_all'):
 if r['card']=='0':data[r['text'],int(r['words_in_a_pass'])][r['part']]+=float(r['us_with_stamp'])
for r in load('launch_lists'):
 if r['card']!='0':continue
 key=r['text'],int(r['words_in_a_pass']);calls[key][r['kernel'].replace('vj_hy41_','')]+=1;groups[key].add(int(r['stamp_group']))
plain={(r['text'],int(r['words_in_a_pass'])):float(r['us_plain']) for r in load('steps')}
for ctx in ['8K','200K']:
 t=ctx+' drafts';a,b=data[t,1],data[t,4];raw=data[ctx+' raw',1]
 print(ctx,'card0 stamped us raw M1 M2 M3 M4 growth')
 for x in sorted(set(a)|set(b),key=lambda x:a[x]-b[x]):print(f'{x:30}',*(f'{r[x]:7.1f}' for r in (raw,a,data[t,2],data[t,3],b)),f'{b[x]-a[x]:7.1f}')
 print('sum',*(round(sum(r.values()),1) for r in (raw,a,data[t,2],data[t,3],b)),round(sum(b.values())-sum(a.values()),1))
 print('plain',*(plain[t,i] for i in range(1,5)),plain[t,4]-plain[t,1]);print('launches,groups',[(sum(calls[t,i].values()),len(groups[t,i])) for i in range(1,5)])
 print('growth of repeated kernels',[(k,calls[t,1][k],n) for k,n in calls[t,4].items() if n>calls[t,1][k]>0]); print('raw counts',calls[ctx+' raw',1]); print('M4 counts',calls[t,4]);
