#!/usr/bin/env python3
import itertools,json,re
from match_compare import w,run,digest
new=run('A200');assert len(new)==3
old=(w/'cards/cert-bab54646-deep.log').read_text()
assert 'CERT_DRAINED cert-bab54646-deep' in old and 'context 1048576, uncensored weights' in old
assert (w/'cards/cert-bab54646-deep-200k.out').read_text().rstrip().endswith('PASS')
prior=re.findall(r'case ask-([a-f0-9]+): (196012|196153) tokens in, out: ([0-9 ]+)$',old,re.M)
assert [int(x[1]) for x in prior]==[196012,196153,196153]
rows=[]
for label,now,(rid,n,sequence) in zip(('first','drafted','raw'),new,prior):
    a=now['output'];b=list(map(int,sequence.split()));assert b and a
    bits=re.search(r'BITS entry 0 case ask-'+rid+r': (\d+) best logits, hash ([0-9a-f]{16})',old)
    different=[(i,x,y) for i,(x,y) in enumerate(itertools.zip_longest(a,b)) if x!=y]
    row=dict(answer=label,inputs=[len(now['input']),int(n)],fresh_input_sha=now['input_sha'],outputs=[len(a),len(b)],fresh_sha=now['output_sha'],cert_sha=digest(b),first=different[0] if different else None,unequal_positions=len(different),best_equal=now['best']==[int(bits[1]),bits[2]],cert_rid=rid)
    print(label,row['inputs'],row['outputs'],'differences',row['unequal_positions'],'first (0-based,A,M3)',row['first'],'best_equal',row['best_equal'])
    rows.append(row)
verdict='EXACT' if all(not r['unequal_positions'] for r in rows) else 'NOT EXACT'
result=dict(verdict=verdict,arms=['cert-match-A200.log','cert-bab54646-deep.log'],generated_ids_fresh=sum(r['outputs'][0] for r in rows),generated_ids_cert=sum(r['outputs'][1] for r in rows),offset_base=0,rows=rows)
print(verdict,result['generated_ids_fresh'],result['generated_ids_cert'])
path=w/'match-A200-certified-M3.json'
if not path.exists():path.open('x').write(json.dumps(result,indent=2)+'\n')
else:assert json.loads(path.read_text())==json.loads(json.dumps(result))
