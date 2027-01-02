# Paired long A/B: count only zero-disk measurements and use GPU profiles as diagnostics.
from pathlib import Path
from collections import defaultdict
import re,sys
log=Path(sys.argv[1]).read_text()
profiles=log.split('TRACE case=30x1 ')[1:];assert len(profiles)==2
steps=[(int(m),float(t),float(p),float(rate),float(w)) for m,w,rate,t,p in re.findall(r'^RESULT chats=(\d+).*?wall: ([\d.]+) .*?no pauses: ([\d.]+) .*?step median ([\d.]+) p95 ([\d.]+)',log,re.M)]
reads=list(map(int,re.findall('DISK reads since the last result: (\\d+)',log)));assert len(reads)==len(steps)==12
for m in (30,16):
 r=[(*x[1:],reads[j]) for j,x in enumerate(steps) if x[0]==m]
 print('MEASURED',m,'median/p95 ms, tok/s per chat (no pauses, wall), disk reads (A B A B A B):',r)
 print('zero-read A-B in ms',*[round(r[j][0]-r[j+1][0],3) for j in (0,2,4) if r[j][-1]==r[j+1][-1]==0])
print(re.findall('EXACT:.*',log)[-1])
for j in (1,0):
 sums=defaultdict(float);count=defaultdict(int)
 for l,stage,k,c,v in re.findall(r'MRI layer=(\d+) part=(\w+):(\w+) card=(\d) us=([\d.]+).*?case=30x1',profiles[j]):
    if int(l)%4!=3 or int(l)>=40 or stage not in ('full','out','site_attn'):continue
    if stage=='linear' and 'gdn' not in k and 'state' not in k:continue
    sums[k,int(c)]+=float(v); count[k,int(c)]+=1
 print('MEASURED profiled us, 10 full layers,',('new','old')[j])
 for k in sorted({s[0] for s in sums}):print(k,*(f'{sums[k,c]:.1f} ({count[k,c]})' for c in range(3)))
 for k in (('vj_q4_index_dpp','vj_q4_values_lane','vj_q4_full_pipe') if j==0 else ('vj_q4_index_plane','vj_q4_fixed_values','vj_q4_out_rows')):
    assert count[k,0]==count[k,2]==10,(k,count[k,0],count[k,2])
assert not re.search('TIME INVALID',log)
