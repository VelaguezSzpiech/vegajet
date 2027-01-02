import re, json, statistics
from pathlib import Path
w=Path(__file__).resolve().parent; name='cert-G-c8cbdc23';log=(w/'cards'/(name+'.log')).read_text();out=(w/'cards'/(name+'.out')).read_text();rows=[json.loads(line[7:]) for line in out.splitlines() if line.startswith('REPLAY ')]
assert 'PASS replay 7 fresh comparisons + 2 parallel branches' in out
assert len(rows)==16
serves={k:(int(t),int(kept)) for k,t,kept in re.findall(r'SERVE (\w+): (\d+) tokens, (\d+) kept',log)}
ids=re.findall(r'case ask-([a-f0-9]+): (\d+) tokens in, out: ([0-9 ]+)$',log,re.M)
bits={k:(int(n),h) for k,n,h in re.findall(r'BITS entry 0 case ask-([a-f0-9]+): (\d+) best logits, hash ([a-f0-9]+)',log)}
print('records',len(rows),len(serves),len(ids),len(bits));assert len(serves)==len(ids)==len(bits)==16
ordered=[]
for i,(rid,n,t) in enumerate(ids):
    p,kept=serves[rid];assert p==int(n)
    row=rows[i] if i<14 else next(x for x in rows[14:] if x['kept']==kept)
    assert p==row['n'] and kept==row['kept']
    ordered.append(dict(row,request_id=rid,ids=list(map(int,t.split())),best_count=bits[rid][0],best_hash=bits[rid][1]))
assert [x['kept'] for x in ordered[:7]]==[0]*7
assert [x['kept'] for x in ordered[7:14]]==[0,1024,1280,1280,2560,1280,2560]
assert {x['tag']:x['kept'] for x in ordered[14:]}=={'branch':1024,'isolated':0}
for i,row in enumerate(ordered[7:]):
    ref=ordered[i if i<7 else 4];row['equal_ids']=row['ids']==ref['ids'];row['equal_bits']=bits[row['request_id']]==bits[ref['request_id']]
    print(row['tag'],row['n'],row['kept'],len(row['ids']),row['equal_ids'],row['equal_bits'],ref['best_hash'],row['best_hash'],ref['ttft'],row['ttft'],ref['prompt'],row['prompt'])
for label,seq in [('off',ordered[:7]),('multi',ordered[7:14]),('matched cold',ordered[1:7]),('hits',ordered[8:14])]:
 print(label,'rows',sum(x['n'] for x in seq),'kept',sum(x['kept'] for x in seq),'ttft',round(sum(x['ttft'] for x in seq),2),'median',statistics.median(x['ttft'] for x in seq),'prompt',sum(x['prompt'] for x in seq))
print('paired IDs',sum(len(x['ids']) for x in ordered[7:]),'equal',sum(x['equal_ids'] for x in ordered[7:]),'hashes equal',sum(x['equal_bits'] for x in ordered[7:]))
path=w/'G-replay-compared.json';
if not path.exists():path.open('x').write(json.dumps(ordered,indent=2)+'\n')
