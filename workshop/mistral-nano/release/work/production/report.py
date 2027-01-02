from pathlib import Path
import collections,json,statistics,sys
f=Path(sys.argv[1])
traces=[{},{}];phase=None;trial=None;events=[];groups={}
for l in f.read_text().splitlines():
 if l.startswith('rollback trace '):phase=int(l.split()[-1])
 elif l.startswith('VJ_M5N_RESULT ') and phase!=None:
    r=json.loads(l.split(' ',1)[1]);traces[phase][r['id']]=r
 elif l.startswith('BEGIN '):
    trial=tuple(map(int,l.split()[1:]));groups[trial]=[]
 elif l.startswith('NANO_METRICS '):
    r=json.loads(l.split(' ',1)[1])
    if r['prompt']<100000:print('interleaved',r);continue
    groups[trial].append(r)
 elif l.startswith('END '):
    _,n,t,_,wall,_,prose=l.split()
    a=groups[trial]
    if not a:continue
    print(l)
    print('count',len(a),'generated/visible aggregate',*(round(sum(r[k] for r in a)/float(wall),2) for k in ('generated','visible')),'per chat',*(round(sum(r[k] for r in a)/float(wall)/int(n),2) for k in ('generated','visible')))
    print('decode median',*(round(statistics.median(1000*(r[k]-int(k=='generated'))/r['decode_ms'] for r in a),2) for k in ('generated','visible')),'prefill med/max',statistics.median(r['prefill_ms'] for r in a),max(r['prefill_ms'] for r in a),'cached min',min(r['cached'] for r in a))
 elif l.startswith(('INTERLEAVE','thermal pause','active decode lanes','cards released','Nano coarse','Nano exact','sweep pause')):events.append(l)
print('\n'.join(events[-22:]))
if traces[0] and traces[1]:
 a,b=traces
 print('trace counts',len(a),len(b),'equal',sum(a[i]['ids']==b[i]['ids'] for i in a if i in b),'tokens',sum(len(r['ids']) for r in b.values()),'rejections',sum(r['drafted']-r['accepted'] for r in b.values()),'cached',min(r['cached_tokens'] for r in b.values()))
v=[json.loads(line) for line in f.with_suffix('.jsonl').read_text().splitlines()]
print('peak VRAM',max(max(x[1]) for x in v),'J/M',*[max(t[i] for x in v for t in x[2].values()) for i in [0,1]])
