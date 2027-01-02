"""Prove transcript continuity using aggregate lengths only. Read-only."""
import json,sys,struct
from pathlib import Path
w=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(w.parents[1]/'src/tools/m5n'))
from nano import Tekken,TOKENIZER
tok=Tekken(TOKENIZER)
live=w/'live'
received=[json.loads(line.split(' ',1)[1]) for line in (live/'final.log').read_text().splitlines() if line.startswith('NANO_METRICS ')]
assert len(received)==48
questions=json.loads((w.parent/'wave/fixture.json').read_text())
lengths=[]
with (w.parent/'production/fixture/private.bin').open('rb') as refs:
 for i in range(10):
  n=struct.unpack('I',refs.read(4))[0];refs.seek(n*4,1)
  records=list(map(json.loads,(live/'preserve'/f'1-{i}.jsonl').read_text().splitlines()))
  user,assistant,follow=[r['message'] for r in records[4:7]]
  assert user['role']=='user' and user['content'][0]['text']==questions[i] and follow['role']=='user'
  assert assistant['role']=='assistant' and assistant['stopReason']=='length'
  answer=''.join(c['text'] for c in assistant['content'] if c['type']=='text')
  add=len(tok.encode(answer))+1+2+len(tok.encode(follow['content'][0]['text']))
  lengths.append(n+add)
print('Verified all 10 prior model sessions, recomputed resumed length range',min(lengths),max(lengths))
assert sorted(lengths)==sorted(r['prompt'] for r in received[38:])
assert sorted(lengths[i] for i in range(10) if i not in (6,7))==sorted(r['prompt'] for r in received[10:18])
print('PASS exact resumed prompt lengths on 10/10 including the two originally omitted turns')
