"""Repeated K1 trials. Compare only pairs where both reported zero disk reads."""
from pathlib import Path
import collections, statistics as st, re, sys
f=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round11/card11.log')
results=collections.defaultdict(list); disk=None;mode='';live='';exact='';forecast='-'
for line in f.open(errors='replace'):
    if line.startswith('SWITCH VJ_Q4_MTP_LIVE16='):live=line.strip().split('=')[-1]
    if line.startswith('SWITCH VJ_Q4_DRAFT_BALANCE='):mode=line.strip().split('=')[-1]
    if line.startswith('DRAFT_AHEAD '):forecast=line.strip().split('matched=')[-1]
    if line.startswith('ROUND '):
        n,k,r,*ph=map(float,re.findall(r'[.\d]+',line));assert len(ph)==4
    if line.startswith('DISK reads since'):disk=int(line.split(':')[-1])
    if line.startswith('EXACT:'):exact=line.strip();print(exact)
    if 'differs at' in line:print(line.rstrip())
    if not line.startswith('RESULT '):continue
    m=re.match(r'RESULT chats=(\d+) K=(\d+).*?no pauses: ([.\d]+) per chat, ([.\d]+) slowest, .*?step median ([.\d]+) p95 ([.\d]+).*?rows ([.\d]+).*?drafts held (\d+)/(\d+)',line)
    n,k,a,b,t,p95,rows,h,d=map(float,m.groups());assert 'restarts 0' in line and disk is not None
    arm='plain' if k==0 else ('live' if live else '')+(mode or 'old')
    tok=1+h/(n*r) if k else 1;total=1000*tok/a
    print('MEASURED %d %-6s avg/min %4.1f/%4.1f disk %d median %.2f p95 %.2f rows %.1f held %d/%d matched %s DERIVED tok/step %.3f mean step %.3f ms/token %.3f'%(n,arm,a,b,disk,t,p95,rows,h,d,forecast,tok,total,1000/a))
    if k:results[n,arm].append((1000/a,1000/b,total,t,p95,disk,a,b,rows,tok,*ph,ph[0]+ph[1]))
    disk=None;forecast='-'
if not exact:sys.exit(1)
assert ' 0 runs differ' in exact
for n in (16,20,24):
    for arm in ('old','28','29','30','liveold','live30'):
        clean=[a for a in results[n,arm] if a[5]==0]
        if clean:print('DERIVED',n,arm,'clean',len(clean),'avg/min/median/p95/rows/tokens/input/upload/cards',*[round(st.mean(a[j] for a in clean),3) for j in (6,7,3,4,8,9,10,11,12)])
    for i,j in [('old','28'),('old','29'),('old','30'),('old','liveold'),('old','live30'),('30','live30')]:
        if not results[n,j]:continue
        for k,metric in [(0,'ms/token'),(1,'slowest ms/token'),(2,'mean step'),(3,'median step'),(4,'p95'),(11,'upload and recording'),(12,'cards')]:
            pairs=[a[k]-b[k] for a,b in zip(results[n,i],results[n,j]) if a[5]==0 and b[5]==0]
            if pairs:print('DERIVED',n,i+'->'+j,metric,'savings',*[round(x,3) for x in pairs],'mean',round(st.mean(pairs),3))
