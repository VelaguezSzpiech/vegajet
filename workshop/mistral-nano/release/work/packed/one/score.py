import json,sys
from pathlib import Path
sys.path.insert(0,'../../src/tools/m5n')
from nano import Tekken,TOKENIZER
tok=Tekken(TOKENIZER);d=0
for name in sys.argv[1:]:
 rows={}
 for line in Path(name).read_text().splitlines():
    if line.startswith('row probe depth '):d=int(line.split()[-1])
    if line.startswith('VJ_M5N_RESULT '):
        r=json.loads(line.split(' ',1)[1])
        seq=r['ids']
        if seq[0]==tok.special['[THINK]']:
            end=tok.special['[/THINK]']
            seq=seq[seq.index(end)+1:] if end in seq else []
        s=tok.decode([x for x in seq if x!=tok.eos]).lower()
        check=[w in s for w in ('conductor','70dc','74dc')]
        rows.setdefault(d,[]).append((check,s[:120],r['cached_tokens']))
 for d,values in rows.items():
    print(name,d,len(values),sum(all(a[0]) for a in values),'hits',sum(not a[1] for a in values),'clipped',values[0])
