"""Read-only replay of one resident swarm run. Exact means matched raw IDs of that same model."""
import json,os,sys,statistics
from pathlib import Path
w=Path(__file__).absolute().parent
assert os.environ['VJ_REPLAY_ENGINE']=='nano'
rows=json.loads((w/'turns.json').read_text())
corpus={r['id']:r for r in map(json.loads,(w/'suite.jsonl').open())}
def order(turn):
 return [r['ids'] for r in sorted(turn['responses'],key=lambda x:x['id'])]
def key(t):
 return t['arm'],t['label'],t['c'],t['prefix']
raw={key(t):order(t)for t in rows if t['op']=='direct' and not t['k']}
plan=json.loads(sys.stdin.readline())
assert plan['arms']==json.loads(os.environ['VJ_REPLAY_ARMS']) and sys.argv[1:]==plan['arms'] and plan['loads']==1
cases={c['id']for c in plan['cases']}
for arm in plan['arms']:
 for t in rows:
  if t['op']!='direct' or not t['k'] or t['arm']!=arm:continue
  cid=f"{t['label']}_{t['c']}_{t['prefix']}"
  if cid not in cases:continue
  case=corpus[cid]
  assert t['c']==case['concurrency'] and t['n']==case['max_tokens']
  full=t['all256']
  # A golden control can use a measured same-input raw trace only if data
  # proves the native and staged targets are identical and every ID matches.
  source=key(t)
  if arm in ('base','turbo0'):
   k='q8' if arm=='base' else 'turbo'
   if not (w/'golden-identical.json').exists():raise RuntimeError('missing reproduction check')
   if json.loads((w/'golden-identical.json').read_text())[arm]:
    source=(k,*source[1:])
  # Actual peak verify width. Sum of K and target rows counts lanes,
  # including skipped accelerators. Leading prefill is excluded.
  peak=max(i+1 for r in t['responses']for i,n in enumerate(r['steps_by_rows']) if n)
  print(json.dumps(dict(case_id=cid,arm=arm,N=t['c'],M=peak,exact=full and raw.get(source)==order(t),
     ttft_ms=t['first'],decode_tok_s=t['vtps'],wall_s=max(r['wall']for r in t['responses'])/1000,
     thermal_pause_s=t['pause']/1000,tokens_out=min(max(0,r['visible']-1)for r in t['responses']))))
