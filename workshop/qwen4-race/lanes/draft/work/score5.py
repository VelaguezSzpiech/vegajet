"""Read our K3 A/B/C results, without scoring trace runs as speed pairs."""
from pathlib import Path
import collections, statistics as stats, re
log=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round5/card5.log')
settings={}; arms=collections.defaultdict(list); prof=collections.defaultdict(float)
rounds=0;trace=False
for line in log.open(errors='replace'):
    if line.startswith('SWITCH VJ_Q4_'):
        name,v=line.split(' ',1)[1].strip().split('=',1);settings[name]=bool(v)
    code='W' if settings.get('VJ_Q4_DRAFT_WARM') else 'C' if settings.get('VJ_Q4_MTP_QUERY_PREFIX') else 'B' if settings.get('VJ_Q4_MTP_HEAD60') else 'A'
    if line.startswith('ROUND '):
        trace='profiled' in line;rounds=int(re.search(r'rounds=(\d+)',line).group(1))
    if line.startswith('MRI layer=-2 ') and ' card=0 ' in line:
        m=re.search(r'part=(draft_head|draft_full):(\S+) card=0 us=([\d.]+)',line)
        if m:prof[code,m[1],m[2]]+=float(m[3])
    if line.startswith('EXACT:') or 'differs at' in line:print(line.rstrip())
    if not line.startswith('RESULT'):continue
    m=re.match(r'RESULT chats=(\d+) K=(\d+).*?no pauses: ([.\d]+) per chat, ([.\d]+) slowest, .*?step median ([.\d]+).*?rows ([.\d]+).*?drafts held (\d+)/(\d+)',line)
    n,k,a,b,t,r,h,d=m.groups();n,k,h,d=map(int,(n,k,h,d));a,b,t,r=map(float,(a,b,t,r))
    assert 'restarts 0' in line
    issued=1+h/(n*rounds) if k else 1
    kind=('trace' if trace else '')+code if k else 'plain'
    if k and not trace:arms[n,code].append((1000/a,1000/b,t,1000*issued/a,r))
    print('MEASURED %d %s avg/min %.1f/%.1f median %.2fms rows %.1f held %d/%d DERIVED %.3f tok/step %.3f ms/token'%(n,kind,a,b,t,r,h,d,issued,1000/a))
for key,value in sorted(prof.items()):print('MEASURED MRI',*key,'%.2f us/round'%value)
for n in (30,16):
    for i,j in ('AB','BC','AC','CW','AW'):
        if len(arms[n,i])!=2 or len(arms[n,j])!=2:continue
        for id,metric in enumerate(('ms/token','slowest ms/token','median ms','mean ms')):
            pairs=[a[id]-b[id] for a,b in zip(arms[n,i],arms[n,j])]
            print('DERIVED',n,i+'->'+j,metric,'savings %.3f and %.3f, mean %.3f'%(*pairs,stats.mean(pairs)))
