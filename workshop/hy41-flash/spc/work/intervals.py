#!/usr/bin/env python3
"""Summarize C-01 markers, ignoring non-marker text interleaved by serve.py."""
import argparse,pathlib,re,statistics
p=argparse.ArgumentParser();p.add_argument('log',type=pathlib.Path);args=p.parse_args()
fields='wall setup rows submit fence breathe log status progress'.split()
rx=re.compile('PREINTERVAL batch=(\\d+) parts=(\\d+) stamp=(\\d+) '+ ' '.join(k+r'_us=([0-9]+\.[0-9]+)' for k in fields))
s=args.log.read_text(errors='replace'); rows=[]
for m in rx.finditer(s):
 i,parts,stamp=map(int,m.groups()[:3]); values=list(map(float,m.groups()[3:])); assert abs(values[0]-sum(values[1:]))<.1,(i,values)
 rows.append((i,parts,stamp,values))
if not rows: raise SystemExit('No markers; cannot infer sleeps or device time')
print('valid',len(rows),'unparsed',s.count('PREINTERVAL batch=')-len(rows))
starts=[0]+[j for j in range(1,len(rows)) if rows[j][0]!=rows[j-1][0]+1]+[len(rows)]
for l,r in zip(starts,starts[1:]):
 group=rows[l:r];print('batch',group[0][0],'through',group[-1][0], 'count',len(group))
 for n in sorted(set((parts,stamp) for _,parts,stamp,_ in group)):
  part=[v for _,a,b,v in group if (a,b)==n]; print('parts,stamp',n,'count',len(part),'mean ms', {k:round(statistics.mean(col)/1000,4)for k,col in zip(fields,zip(*part))});print('sum ms', {k:round(sum(col)/1000,3)for k,col in zip(fields,zip(*part))})
print('PASS: intervals close. Fence includes device execution; progress includes READ, hard cooling and STOP handling.')
