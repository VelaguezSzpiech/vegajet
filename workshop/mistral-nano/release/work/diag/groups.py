from pathlib import Path
import sys,json,statistics,collections
s=Path(sys.argv[1])
ref={};result={};total=0
for l in s.read_text().splitlines():
 if l.startswith('ARM '):
    if not 'profile' in l.split()[1]:print(l.split(' dense')[0])
    if 'stackprofile' in l:width=l.split()[2];total=0
 elif l.startswith('path rank 0 ') and any(k in l for k in ['block_score','idx_select','block_remap']):total+=float(l.split()[6])/32000
 elif l.startswith('path rank 1:'):print(width,'index',round(total,4))
 elif l.startswith('GROUP '):
    _,n,d=l.split();result={}
 elif l.startswith('VJ_M5N_RESULT '):
    a=json.loads(l.split(' ',1)[1]);result[a['id']]=a['ids']
 elif l.startswith('VJ_M5N_LANES '):
    if not result:continue
    a=json.loads(l.split(' ',1)[1])
    if d=='0':ref=result
    bad=sum(sum(x!=y for x,y in zip(ids,ref[i])) for i,ids in result.items())
    print(n,d,'sum',a['tok_s'],'chat',round(a['tok_s']/int(n),2),'per round',round(a['tokens']/sum(a['steps_by_rows'])/int(n),3),'d/a',a['drafts'],a['drafted'],a['accepted'],'diff',bad,'peak',max(i+1 for i,v in enumerate(a['steps_by_rows']) if v))
    result={}
v=[json.loads(line) for line in s.with_suffix('.jsonl').read_text().splitlines()]
print('peak VRAM',max(max(x[1]) for x in v),'J/M',*[max(t[i] for x in v for t in x[2].values()) for i in [0,1]])
