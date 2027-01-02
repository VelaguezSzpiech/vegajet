from pathlib import Path
import json,re
r=Path('results')
logs=(r/'stock.log').read_text()
rows=[json.loads(s) for s in logs.splitlines() if s.startswith('{"label"')]
bits=re.findall(r'BITS entry 0 case ask-\w+: (\d+) best logits, hash (\w+)',(r/'262144-stock.server').read_text())
ref=re.findall(r'\| (?:A0|B0|A1|B1|A2|rewind|edit) \| ([0-9a-f]{16}) \| ([0-9a-f]{16}) \|',(r/'../../sprint-1227b/requests/G-sessions.result.md').read_text())
assert len(ref)==7
for i in range(0,len(rows),7):
 block=rows[i:i+7]
 print(i,len(block),'ID matches',sum(x['sha']==rows[j]['sha'] for j,x in enumerate(block)),'same bits vs off1',sum(bits[i+j]==bits[j] for j in range(len(block))),'historical G off/multi matches',[sum(bits[i+j][1]==ref[j][a] for j in range(len(block))) for a in range(2)],'TTFT sum',sum(x['first_token_ms'] for x in block),'kept',sum(x['reused_tokens'] for x in block))
 for j,x in enumerate(block):print(x['label'],x['mode'],x['prefix_source'],x['reused_tokens'],x['first_token_ms'],x['sha'][:10],*bits[i+j])
for s in logs.splitlines():
 if s.startswith(('PASS','FAIL','depth','prefix test failed','launcher exit')):print(s)
