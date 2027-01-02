"""Parse only this lane's actual RESULT outputs; report both speed and fairness."""
import re,sys,statistics as st
from pathlib import Path
f=Path(__file__).parent/(sys.argv[1]+'3.log')
variant={}; records=[];rounds=None
for line in f.read_text(errors='replace').splitlines():
    if line.startswith('SWITCH VJ_Q4_'):
        k,v=line.split(' ',1)[1].split('=',1);variant[k]=bool(v)
    if line.startswith(('AUDIT place','AUDIT history','EXACT:','AUDIT so far:')) or 'differs at' in line:print(line)
    if line.startswith('ROUND '):rounds=int(re.search(r'rounds=(\d+)',line).group(1))
    if not line.startswith('RESULT'):continue
    m=re.match(r'RESULT chats=(\d+) K=(\d+).*?no pauses: ([.\d]+) per chat, ([.\d]+) slowest, .*?step median ([.\d]+).*?rows ([.\d]+).*?drafts held (\d+)/(\d+)',line)
    n,k,a,b,t,r,h,d=m.groups();n,k,h,d=map(int,(n,k,h,d));a,b,t,r=map(float,(a,b,t,r))
    v='plain' if k==0 else '+'.join(label for label,key in [('load','DRAFT_LOAD'),('copy','COPY_ONLY'),('tails','MTP_TAILS'),('fit','DRAFT_FIT')] if variant.get('VJ_Q4_'+key)) or 'legacy'
    # No restarts on these runs. Use exact counts rather than rounded row means.
    assert 'restarts 0' in line
    issued=1+h/(rounds*n) if rounds else 1
    rounds=None
    print('MEASURED %2d %-16s avg/min %5.1f/%5.1f ms %6.2f rows %4.1f held %4d/%4d DERIVED tok/round %.3f'%(n,v,a,b,t,r,h,d,issued));records.append((n,v,a,b,t))
if len(records)==21:
    for i,c in enumerate((30,16)):
        runs=records[11+i:19:2];assert all(x[0]==c for x in runs)
        assert [x[1] for x in runs]==['load','load+tails']*2
        for label,j in [('avg',2),('slowest',3)]:
            v=[1000/x[j] for x in runs];delta=[v[k]-v[k+1] for k in (0,2)]
            print('DERIVED %d %s A/B/A/B ms/token %s mean saving %.3f range %.3f..%.3f'%(c,label,','.join('%.3f'%s for s in v),st.mean(delta),min(delta),max(delta)))
