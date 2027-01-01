"""Summarize same-load net speed, useful tokens and disk-free paired savings."""
from pathlib import Path
import collections,statistics as st,re,sys
f=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round7/card7.log')
results=collections.defaultdict(list); disk=None;mode='';exact=''
for line in f.open(errors='replace'):
    if line.startswith('SWITCH VJ_Q4_DRAFT_BREADTH='):mode=line.strip().split('=')[-1]
    if line.startswith('ROUND '):
        n,k,r,*ph=map(float,re.findall(r'[.\d]+',line));assert len(ph)==4
    if line.startswith('DISK reads since'):disk=int(line.split(':')[-1])
    if line.startswith('EXACT:'):exact=line.strip();print(exact)
    if 'differs at' in line:print(line.rstrip())
    if not line.startswith('RESULT '):continue
    m=re.match(r'RESULT chats=(\d+) K=(\d+).*?no pauses: ([.\d]+) per chat, ([.\d]+) slowest, .*?step median ([.\d]+) p95 ([.\d]+).*?rows ([.\d]+).*?drafts held (\d+)/(\d+)',line)
    n,k,a,b,t,p95,rows,h,d=map(float,m.groups());assert 'restarts 0' in line and disk is not None
    arm='plain' if k==0 else 'first' if k==1 else {'':'old','1':'budget','2':'fair'}[mode]
    tok=1+h/(n*r) if k else 1;total=1000*tok/a
    print('MEASURED %d %-6s avg/min %4.1f/%4.1f disk %d median %.2f p95 %.2f rows %.1f held %d/%d DERIVED tok/step %.3f mean step %.3f ms/token %.3f'%(n,arm,a,b,disk,t,p95,rows,h,d,tok,total,1000/a))
    results[n,arm].append((1000/a,1000/b,total,t,p95,disk))
    disk=None
if not exact:sys.exit(1)
assert ' 0 runs differ' in exact
for n in (30,16,20,24):
    for i,j in [('first','budget'),('budget','fair'),('first','fair')]:
        for k,metric in enumerate(('ms/token','slowest ms/token','mean step','median step','p95')):
            pairs=[a[k]-b[k] for a,b in zip(results[n,i],results[n,j]) if a[5]==0 and b[5]==0]
            if pairs:print('DERIVED',n,i+'->'+j,metric,'savings',*[round(x,3) for x in pairs],'mean',round(st.mean(pairs),3))
