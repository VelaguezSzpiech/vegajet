import json,re,statistics as st,random,math
from pathlib import Path
r=Path('results')
rows=[json.loads(l) for l in open(r/'main.jsonl')]
bits=re.findall(r'BITS entry 0 case ask-\w+: (\d+) best logits, hash (\w+)',(r/'1048576-overlay.server').read_text())
print('requests',len(rows),'bits',len(bits))
def subset(pre):return [x for x in rows if x['label'].startswith(pre)]
for i in range(0,24,4):
 b=rows[i:i+4]
 print(b[0]['label'],len(set(x['sha'] for x in b)),'ID sequences',bits[i:i+4],[x['reused_tokens'] for x in b])
code=subset('code-')
print('code hashes',len(set(x['sha'] for x in code)),set(bits[24:39]))
rat=[]
for i in range(5):
 a,b,c=[x['tokens_per_second'] for x in code[3*i:3*i+3]]
 rat.append((b/((a+c)/2))**(1 if i%2==0 else -1))
print('ratios',rat)
rng=random.Random(1229)
bt=sorted(st.median(rng.choices(rat,k=5)) for _ in range(10000))
print('median and interval',st.median(rat),bt[250],bt[9749])
for d in '01':
 print('draft',d,st.median(x['tokens_per_second'] for x in code if x['label'].endswith(d)))
for c in (1,2,4,8):
 a=subset(f'client-{c}-')
 if not a:continue
 span=max(x['start']+x['wall'] for x in a)-min(x['start'] for x in a)
 print('clients',c,'wall',round(span,3),'aggregate',round(sum(x['usage']['completion_tokens'] for x in a)/span,2),'ttft median/max',st.median(x['first_token_ms'] for x in a),max(x['first_token_ms'] for x in a))
for mode in ('high','no_think'):
 a=subset('math-'+mode)
 print(mode,len(a),sum((x['answer'] or '').strip()==str((17+i)*(23+i)+9) for i,x in enumerate(a)),sum(x['usage']['completion_tokens'] for x in a),sum(x['wall'] for x in a))
for x in subset('8k-'):print(x['label'],x['sha'],x['tokens_per_second'],x['prompt_ms'])
