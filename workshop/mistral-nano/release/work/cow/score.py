import json,sys,statistics,re
from pathlib import Path
f=Path(sys.argv[1]);s=f.read_text()
v=[json.loads(line) for line in f.with_suffix('.jsonl').read_text().splitlines()]
print('peak VRAM',max(max(x[1]) for x in v),'J/M',*[max(t[i] for x in v for t in x[2].values()) for i in [0,1]])
r=[json.loads(line.split(' ',1)[1]) for line in s.splitlines() if line.startswith('NANO_METRICS ')]
for t in (1,2):
 a=[x for x in r if (x['prompt']>250060)==(t==2) and x['generated']>32 and (x['prompt']<250016 or x['prompt']>250060)]
 if not a:continue
 print(t,len(a),min(x['cached'] for x in a),statistics.median(x['prefill_ms'] for x in a),*[statistics.median(1000*(x[k]-int(k=='generated'))/x['decode_ms'] for x in a) for k in ('generated','visible')])
 m=re.search(r'^turn '+str(t)+r' wall ([.0-9]+) prose (\d+)',s,re.M)
 if m:print('aggregate generated,visible wall',*[sum(x[k] for x in a)/float(m[1]) for k in ('generated','visible')],m[2],'prose')
print('\n'.join(l for l in s.splitlines() if l.startswith(('wide ','exact ','active decode lanes 10','thermal ','cards released'))))
