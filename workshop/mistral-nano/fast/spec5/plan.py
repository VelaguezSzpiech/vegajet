"""Fresh English task groups. No prompt, question or answer from the training capture."""
import json,array,os,sys,hashlib
from pathlib import Path
w=Path(__file__).absolute().parent
b=w.parent
sys.path.insert(0,str(Path(os.environ['P'])/'tools/m5n'))
from nano import Tekken,TOKENIZER
t=Tekken(TOKENIZER);d=w/'inputs'
assert [t.special[s]for s in ('[/INST]','[THINK]','[/THINK]')]==[4,34,35]
def write(name,i,ids,n):
 assert 1<len(ids)<=896-n and max(ids)<262144 and min(ids)>=0
 dst=d/f'{name}.{i}.ids'
 dst.write_bytes(array.array('i',ids).tobytes())
 return t.decode(ids)
p=['a mountain radio operator and her youngest volunteer after a winter blackout',
'a retired glassblower teaching a theatre group to build convincing props',
'two new city gardeners sharing the driest summer plot',
'the last stop of a traveling veterinary clinic',
'a lighthouse archivist looking for the owner of a postcard',
'the morning shift inside a small neighborhood bread cooperative',
'opening night at a rural railway museum',
'a violin bow maker and a visiting student from abroad',
'a newspaper illustrator documenting a year of street repairs',
'the last two keepers of a volunteer weather station',
'a harbor cook and a tour guide trying to save the autumn food festival']
z=['a stable k-way merge for input streams with equal keys and uneven sizes',
'finding the shortest safe path in a maze with keys and doors',
'merging calendar reservations across an overnight boundary',
'maintaining a rolling median with duplicate values',
'finding a minimum spanning forest of an undirected graph',
'computing the maximum sum among subarrays of bounded length',
'encoding an integer stream with bounded run lengths',
'sorting a build graph with parallel job limits',
'matching volunteers to non-overlapping two-hour shifts',
'detecting a cycle reachable from a given vertex',
'assigning costs to paths in a rectangular grid with blocked cells']
start=' paragraph. Switch to this independent English request.\n'
def prompt(kind,i):
 if kind=='prose':
  text=f'Write a 750-word narrative about {p[i]}. Open with an immediate choice someone must make and develop the story through concrete actions, sounds and dialogue. End with a consequence a month later. Give the complete article.'
  intro='## At the beginning\n\n'
 else:
  text=f'Construct a programming lesson about {z[i]}. First describe the data model and walk through a nontrivial worked example. Give the complete Python implementation, five detailed tests and proofs of correctness and complexity. Use at least 650 words.'
  intro='## The task\n\n'
 return t.encode(start+text)+[4,34,35]+t.encode(intro)
queries={}
for c in [1,10]:
 regime='single'if c==1 else 'swarm'
 rows=[]
 for kind in ['prose','code']:
  label=f'{kind}{c}'
  strings=[write(label,i,prompt(kind,i if c==1 else i+1),256)for i in range(c)]
  assert len(set(strings))==c
  rows.append(dict(id=label,concurrency=c,regime=regime,weight=1,max_tokens=256,target_ctx=249984,
                   prompt=strings[0],prompts=strings))
 (w/(regime+'.jsonl')).write_text(''.join(json.dumps(x)+'\n'for x in rows))
for i in range(10):
 for key in ['facts','think_mix']:
  (d/f'{key}.{i}.ids').write_bytes((b/'swarm4/inputs'/f'{key}.{i}.ids').read_bytes())
roles=['first','test','last']
def cases(k):
 for c in (1,10):
  for kind in ['prose','code']:
   yield f'measure direct {kind}{c} {c} {k} 256 0'
  yield f'measure answer think_mix {c} {k} 732 0.85'
  for scale in [0,.85]:
   yield f'measure recall facts {c} {k} 844 {scale}'
plan=[]
for i,role in enumerate(roles):
 arm='cand'if i==1 else 'base'
 plan.append(f'variant {role} {arm}')
 plan.append(f'measure teacher {role}W1 10 1 640 0')
 if i==0: plan.extend(cases(0))
 plan.extend(cases(2))
assert len(plan)==46
(w/'pair.plan').write_text('\n'.join(plan)+'\n')
print('Plan 3 arms 43 cohorts, 22 unique direct prompts, native 640 logits, single and swarm')
