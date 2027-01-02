#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Build the waits-for DAG of the 127 whole-step launches of best6+tail3 from a whole10 COST log
and report the longest dependent chain, launch pay, read floor and exchange time along it."""
import re,sys,collections
path=sys.argv[1] if len(sys.argv)>1 else '/srv/dev/projects/hy41-flash/draft/work/cards/whole10.log'
case=sys.argv[2] if len(sys.argv)>2 else '1'
L=[]; meta=[]
pos='pos=1 ' if case=='0' else 'pos=2048 '
for l in open(path,errors='ignore'):
 if l.startswith('COST') and 'arm=best6+tail3' in l and f'case={case} {pos}' in l and 'card=0' in l:
  m=re.search(r'weights=(\d+) bytes=(\d+) rows=7 launches=1 us=([\d.]+) name=(\S+)',l)
  if m: L.append((m[4].replace('vj_hy41_draft_',''),float(m[3]))); meta.append((int(m[1]),int(m[2])))
if len(L)!=127: raise SystemExit(f'expected 127 launches, got {len(L)} (COST log or arm changed)')
pred=[set() for _ in range(127)]
def s(i,*ps): pred[i]=set(ps)
s(0); s(1,0); s(2); s(3,1,2); s(4,3,0,1)
for k in range(5):
 b=5+18*k
 if k==0: s(b,4)
 else: s(b,b-18+17,b-18+13)
 s(b+1,b); s(b+2,b+1); s(b+3,b+2); s(b+4,b); s(b+5,b+3)
 s(b+6,b+5,b+4); s(b+7,b+6); s(b+8,b+7,b+4); s(b+9,b+8,b+1)
 s(b+10,b+9); s(b+11,b+10); s(b+12,b+11); s(b+13,b+12,b+0)
 s(b+14,b+13); s(b+15,b+14); s(b+16,b+15); s(b+17,b+16)
s(95,94,90); s(96,95)
for m in range(3):
 t=97+10*m
 if m: s(t,t-1)
 s(t+1,95); s(t+2,t); s(t+3,t+2,t+1); s(t+4,t+3); s(t+5,t+4); s(t+6,t+5)
 s(t+7,t+6,96); s(t+8,t+6,95); s(t+9,t+7)
st=[0.0]*127; par=[None]*127
for i in range(127):
 if pred[i]: j=max(pred[i],key=lambda j:st[j]); st[i]=st[j]; par[i]=j
 st[i]+=L[i][1]
end=max(range(127),key=lambda i:st[i]); p=[]; c=end
while c is not None: p.append(c); c=par[c]
p.reverse()
crit=sum(L[i][1] for i in p); bmax=sum(max(meta[i]) for i in p)
exch=sum(L[i][1] for i in p if L[i][0] in ('ar','pick'))
print(f'case={case} path_launches={len(p)} chain_us={crit:.1f} launch_pay_2.9={2.9*len(p):.1f} '
      f'read_bytes={bmax/1e6:.2f}MB floor862={bmax/862e3:.1f}us exchange_us={exch:.1f}')
