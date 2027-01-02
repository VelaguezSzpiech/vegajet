from pathlib import Path
import json,sys
def get(path):
 s=Path(path).read_text().splitlines()
 results={}
 for line in s:
    if line.startswith('row probe depth '):
        d=int(line.split()[-1])
        results[d]={}
    if line.startswith('VJ_M5N_RESULT '):
        o=json.loads(line.split(' ',1)[1])
        results[d][int(o['id'])]=o['ids']
    if line.startswith('VJ_M5N_LANES '):
        o=json.loads(line.split(' ',1)[1])
        print(d,o['tok_s'],o['steps_by_rows'],o['drafted'],o['accepted'])
 return results,{(o['turn'],o['i']):o['sha'] for o in (json.JSONDecoder().raw_decode(l[i:])[0] for l in s for i in range(len(l)) if l.startswith('{"turn":',i))}
baseline,prose=get(sys.argv[1])
for path in sys.argv[2:]:
 print(path)
 r,p=get(path)
 for d,b in r.items():
    print('depth',d,'equal IDs',sum(x==y for i in b for x,y in zip(baseline[0][i],b[i])),'/',sum(map(len,b.values())))
 print('prose exact',sum(prose.get(k)==v for k,v in p.items()),len(p))
