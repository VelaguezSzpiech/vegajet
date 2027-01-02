"""Score paired disk-free K1 trials. Latin ordering at 20 and 24, 16 controls."""
from pathlib import Path
import collections, statistics as st, re, sys
f=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round8/card8.log')
results=collections.defaultdict(list); disk=None;mid='';fair='';fit='';limited='';exact=''
for line in f.open(errors='replace'):
    if line.startswith('SWITCH VJ_Q4_DRAFT_MID='):mid=line.strip().split('=')[-1]
    if line.startswith('SWITCH VJ_Q4_DRAFT_FIT='):fit=line.strip().split('=')[-1]
    if line.startswith('SWITCH VJ_Q4_DRAFT_TEST32='):limited=line.strip().split('=')[-1]
    if line.startswith('SWITCH VJ_Q4_DRAFT_FAIR16='):fair=line.strip().split('=')[-1]
    if line.startswith('ROUND '):
        n,k,r,*ph=map(float,re.findall(r'[.\d]+',line));assert len(ph)==4
    if line.startswith('DISK reads since'):disk=int(line.split(':')[-1])
    if line.startswith('EXACT:'):exact=line.strip();print(exact)
    if 'differs at' in line:print(line.rstrip())
    if not line.startswith('RESULT '):continue
    m=re.match(r'RESULT chats=(\d+) K=(\d+).*?no pauses: ([.\d]+) per chat, ([.\d]+) slowest, .*?step median ([.\d]+) p95 ([.\d]+).*?rows ([.\d]+).*?drafts held (\d+)/(\d+)',line)
    n,k,a,b,t,p95,rows,h,d=map(float,m.groups());assert 'restarts 0' in line and disk is not None
    arm='plain' if k==0 else (('fair16' if fair else 'cap' if limited else 'first')+('+fit' if fit else '')) if n==16 else {'':'first','1':'swap','2':'price'}[mid]
    tok=1+h/(n*r) if k else 1;total=1000*tok/a
    print('MEASURED %d %-6s avg/min %4.1f/%4.1f disk %d median %.2f p95 %.2f rows %.1f held %d/%d DERIVED tok/step %.3f mean step %.3f ms/token %.3f'%(n,arm,a,b,disk,t,p95,rows,h,d,tok,total,1000/a))
    results[n,arm].append((1000/a,1000/b,total,t,p95,disk,a,b,rows,tok))
    disk=None
if not exact:sys.exit(1)
assert ' 0 runs differ' in exact
for n in (20,24,16):
    for arm in (['first','cap','fair16','cap+fit','fair16+fit'] if n==16 else ['first','swap','price']):
        clean=[a for a in results[n,arm] if a[5]==0]
        if clean:print('DERIVED',n,arm,'clean',len(clean),'avg/min/median/p95/rows/tokens',*[round(st.mean(a[j] for a in clean),3) for j in (6,7,3,4,8,9)])
    for i,j in ([('first','cap'),('cap','fair16'),('cap+fit','fair16+fit'),('first','fair16'),('fair16','fair16+fit')] if n==16 else [('first','swap'),('swap','price'),('first','price')]):
        for k,metric in enumerate(('ms/token','slowest ms/token','mean step','median step','p95')):
            pairs=[a[k]-b[k] for a,b in zip(results[n,i],results[n,j]) if a[5]==0 and b[5]==0]
            if pairs:print('DERIVED',n,i+'->'+j,metric,'savings',*[round(x,3) for x in pairs],'mean',round(st.mean(pairs),3))
