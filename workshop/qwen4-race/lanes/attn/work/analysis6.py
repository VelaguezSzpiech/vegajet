# Unstamped step medians decide speed. The two profiled steps only explain it.
from collections import defaultdict
from pathlib import Path
import sys,re,csv
f=Path(sys.argv[1]); data=f.read_text()
profiles=data.split('TRACE case=30x1 ')[1:];assert len(profiles)==2
steps=[(int(m),float(t),float(p),float(rate)) for m,rate,t,p in re.findall(r'^RESULT chats=(\d+).*?no pauses: ([\d.]+) .*?step median ([\d.]+) p95 ([\d.]+)',data,re.M)]
reads=list(map(int,re.findall('DISK reads since the last result: (\\d+)',data)));assert len(reads)==len(steps)==17
mask=0; observed=[]
for line in data.splitlines():
 for name,bit in [('VJ_Q4_INDEX_LOCAL',1),('VJ_Q4_SELECT_CUT',2)]:
  if line.startswith('SWITCH '+name+'='):mask=mask|bit if line.endswith('=1') else mask&~bit
 if line.startswith('RESULT '):observed.append(mask)
assert observed==[0,0,3,3,0,0,3,3,0,1,3,2,0,2,3,1,0],observed
assert all(x[0]==30 for x in steps[8:])
for m in (30,16):
 r=[(x[1],x[2],x[3],reads[j]) for j,x in enumerate(steps[:8]) if x[0]==m]
 print('MEASURED',m,'median/p95 ms, tok/s per chat, disk reads (A B A B):',r)
 print('pair differences in ms',round(r[0][0]-r[1][0],3),round(r[2][0]-r[3][0],3))
print(re.findall('EXACT:.*',data)[-1])
for bit,name in enumerate(('old','project','cut','both')):
 arms=[(steps[j][1],reads[j]) for j in range(8,17) if observed[j]==bit];clean=[t for t,r in arms if r==0]
 print('MEASURED 30 extra',name,arms,'clean mean',round(sum(clean)/len(clean),3) if clean else '-')
acc=defaultdict(float); parts=defaultdict(float)
for i,t in enumerate(profiles):
 for l,stage,k,c,v in re.findall(r'MRI layer=(\d+) part=(\w+):(\w+) card=(\d) us=([\d.]+).*?case=30x1',t):
    if int(l)%4!=3 or int(l)>=40 or stage not in ('full','out','site_attn'): continue
    if stage!='full':p=stage
    elif 'values' in k:p='V'
    elif 'scores' in k:p='QK'
    elif 'weights' in k:p='weights'
    elif 'scan_share' in k:p='share'
    elif 'index_plane' in k or 'blocks_' in k:p='scan'
    elif 'select' in k:p='select'
    elif '_hc_' in k:p='mix'
    elif 'bf16' in k or 'local_project' in k:p='index_in'
    elif 'packed' in k:p='store'
    else:p='full_in'
    acc[i,int(l),int(c),p]+=float(v);parts[p,i,int(c)]+=float(v)
print('MEASURED profiled us, ten layers, old vs new, card0/1/2')
with f.with_suffix('.csv').open('w') as out:
 w=csv.writer(out);w.writerow(['layer','card','part','old_us','new_us'])
 for p in sorted({k[-1] for k in acc}):
    print(p,*(round(parts[p,j,c],1) for j in (1,0) for c in range(3)))
    for l in range(3,40,4):
        for c in range(3):w.writerow([l,c,p,acc[1,l,c,p],acc[0,l,c,p]])
for j in (1,0):
 excess=sum(acc[j,l,1,'site_attn']-max(acc[j,l,0,'site_attn'],acc[j,l,2,'site_attn']) for l in range(3,40,4))
 print('DERIVED',('new','old')[j],'middle rank excess us/layer',round(excess/10,2))
