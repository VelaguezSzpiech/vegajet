"""Lane-local K3 A/B/C and K1 diagnostic results. No scrolling averages across disk faults."""
from pathlib import Path
import collections,statistics as st,re,sys
f=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round6/card6.log')
results=collections.defaultdict(list); disk=None;settings={};exact=''
for line in f.open(errors='replace'):
    if line.startswith('SWITCH VJ_Q4_'):
        name,v=line.split(' ',1)[1].strip().split('=',1);settings[name]=bool(v)
    if line.startswith('ROUND '):
        n,k,r,*ph=map(float,re.findall(r'[.\d]+',line));assert len(ph)==4
    if line.startswith('DISK reads since'):disk=int(line.split(':')[-1])
    if line.startswith('EXACT:'):exact=line.strip();print(exact)
    if 'differs at' in line:print(line.rstrip())
    if not line.startswith('RESULT '):continue
    m=re.match(r'RESULT chats=(\d+) K=(\d+).*?no pauses: ([.\d]+) per chat, ([.\d]+) slowest, .*?step median ([.\d]+).*?rows ([.\d]+).*?drafts held (\d+)/(\d+)',line)
    n,k,a,b,t,rows,h,d=map(float,m.groups());assert 'restarts 0' in line and disk is not None
    arm='plain' if k==0 else 'one' if k==1 else 'C' if settings.get('VJ_Q4_VERIFY_STAGE') else 'B' if settings.get('VJ_Q4_VERIFY_WARM') else 'A'
    tok=1+h/(n*r) if k else 1;total=1000*tok/a
    print('MEASURED %d %-5s avg/min %4.1f/%4.1f disk %d median %.2f rows %.1f held %d/%d inputs %.3f DERIVED tok/step %.3f mean step %.3f ms/token %.3f'%(n,arm,a,b,disk,t,rows,h,d,ph[0] if k else 0,tok,total,1000/a))
    results[n,arm].append((1000/a,1000/b,total,t,ph[0] if k else 0,ph[2] if k else 0,disk))
    disk=None
if not exact:sys.exit(1)
assert ' 0 runs differ' in exact
for n in (30,16):
    for i,j in [('A','B'),('B','C'),('A','C'),('C','one'),('plain','C')]:
        assert len(results[n,i])==2 and len(results[n,j])==2
        for k,metric in enumerate(('ms/token','slowest ms/token','mean step','median step','inputs','cards')):
            pairs=[a[k]-b[k] for a,b in zip(results[n,i],results[n,j]) if a[6]==0 and b[6]==0]
            if pairs:print('DERIVED',n,i+'->'+j,metric,'savings',*[round(x,3) for x in pairs],'mean',round(st.mean(pairs),3))
