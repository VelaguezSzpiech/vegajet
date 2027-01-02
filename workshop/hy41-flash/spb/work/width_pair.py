#!/usr/bin/env python3
# Read D's completed A/B/A only. No queue calls or submissions.
from pathlib import Path
import re,sys
p=Path(__file__).resolve().parents[2]/'spd/work'
pre=sys.argv[1] if len(sys.argv)>1 else 'T'
cols=[]
for arm in ('A1','B1','A2'):
 n=pre+'-'+arm
 log=(p/'cards'/f'{n}.log').read_text(); run=(p/f'{n}.runner').read_text()
 assert '6 of 6 facts' in log and '1 passed' in run and 'PASS tokens and best logits' in run
 rows=re.findall(r'^MEASURED VERIFY .*? case (\S+) rows (\d+): (\d+) passes, .*?median (\d+)',log,re.M)
 assert len(rows)==9 and rows[-1][2]=='399'
 vals={(i//4,int(m)):(int(v),int(cnt)) for i,(_,m,cnt,v) in enumerate(rows)}
 print(n,vals, re.findall(r'^ok .*?([0-9.]+) tok/s',log,re.M))
 cols.append(vals)
for i in range(3):
 gained=0
 for m in range(1,5 if i!=2 else 2):
  (a,na),(b,nb),(c,nc)=[r[i,m] for r in cols]
  assert na==nb==nc
  d=(a+c)*.5-b; gained+=d*na
  print(('first','next','raw')[i],m,na,'medians',a,b,c,'saved_us',d,'bracket',sorted((a-b,c-b)))
 print('derived sum of same-count median savings ms',round(gained/1000,3))
