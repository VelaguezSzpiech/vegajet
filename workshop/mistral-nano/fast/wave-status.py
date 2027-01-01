from pathlib import Path
import collections,json,os,statistics,sys,math
from statistics import median,mean
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse,stats,compact,Tekken,TOKENIZER
b=Path(__file__).resolve().parent
name=sys.argv[1]
log=b/(name+'.log')
lines=log.read_text().splitlines()
if lines and log.read_bytes()[-1:]!=b'\n':lines.pop()
last=[x for x in lines if x.startswith('FAST_ARM ')]
print(last[-1] if last else (lines[-1][:160] if lines else 'Starting'))
try:arms=parse(log)
except Exception as e:print('pending',e);raise SystemExit
diag=collections.defaultdict(dict); recall=[]; decode=collections.defaultdict(list)
ctx=json.loads((b/'pi-fixture/manifest.json').read_text())
tok=Tekken(TOKENIZER) if '--visible' in sys.argv else None
for a in arms:
    variant=a['variant']
    if a['op']=='verify' and 'ms' in a and variant.startswith('fixed/'):
        diag[a['stop'],variant][a['m']]=a['ms']
    if a['op']=='recall' and 'total' in a and tok:
        recall.append((a['stop'],a['c'],variant,[r['correct'] for r in stats(a,tok,ctx)]))
    if a['op']!='decode' or 'total' not in a:continue
    role,arm=variant.split('/')
    if role not in ('trial','confirm','pairtrial','pairconfirm','raw'):continue
    data=stats(a,tok,ctx)
    if tok:assert all(x['visible']==256 for x in data)
    times=[x['tokens_s'] for x in data]
    decode[a['c'],a['stop'],('raw' if not a['m'] else arm),a['name']].append((median(times),min(times),a['total']['heat_pause_ms']))
for key,d in diag.items():
    print(*key,'/'.join(f'{d.get(m,float("nan")):.3f}' for m in (1,4,8,12)))
if recall:print('recall',recall)
for k in sorted(set(k[:3] for k in decode)):
    print(*k,' '.join(' / '.join(str(round(median(r[0] for r in decode[*k,task]),1)) if decode[*k,task] else '-' for task in ('prose','code','edit')) for _ in range(1)),sum(r[2] for task in ('prose','code','edit') for r in decode[*k,task]))
readings=[json.loads(l)for l in (b/(name+'.jsonl')).read_text().splitlines() if l.endswith(']')]
vr=[int(x.split()[1])for x in (b/(name+'.jsonl.vr')).read_text().splitlines()if len(x.split())==2]
print('peak GiB',*(round(max(r[1][k]for r in readings),3) for k in range(3)),'temps',*(max(v[k]for r in readings for v in r[2].values())for k in (0,1)),'VrMem1',max(vr),'elapsed',round(readings[-1][0]-readings[0][0]),'replays, bad, errors',sum(x.startswith('SAME_WIDTH ') for x in lines),sum(x.startswith('SAME_WIDTH ')and not x.endswith(' 0')for x in lines),sum('ERROR' in x for x in lines))
