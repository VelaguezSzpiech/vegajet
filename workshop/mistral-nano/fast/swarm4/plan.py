from pathlib import Path
import array,hashlib,json,sys,struct
w=Path(__file__).absolute().parent
b=w.parent
p=Path('/srv/dev/projects/m5n-fast')
r=b.parent/'release/work'
sys.path.insert(0,str(p/'tools/m5n'))
from nano import Tekken,TOKENIZER
t=Tekken(TOKENIZER); d=w/'inputs'; ext=' Give the complete answer directly, with at least 600 words including all requested details.'
def orig(name,i):
 a=array.array('i');a.frombytes((b/'bench'/f'{name}.{i}.ids').read_bytes());return list(a)
def after(q,title):
 return t.encode(q+ext)+[4,34,35]+t.encode(title)
def save(label,i,tail,limit):
 assert len(tail)+limit<=896,(label,i,len(tail),limit)
 assert tail and max(tail)<262144 and min(tail)>=0
 (d/f'{label}.{i}.ids').write_bytes(array.array('i',tail).tobytes())
 return t.decode(tail)
assert [t.special[s]for s in ('[/INST]','[THINK]','[/THINK]')]==[4,34,35]
recall=(r/'packed/one/recall.bin').read_bytes()
assert len(recall)==2040 and struct.unpack_from('I',recall)[0]==50
prose=['a ferry captain training a new crew','a volunteer repairing antique clocks','the last day of a community orchard','a tidal marsh restoration','a night shift at a city bakery','mapping water on a small island']
code=['scheduling talks in two venues','minimum-cost bicycle rental','counting weighted paths in an acyclic graph','merging sensor intervals','a bounded circular event log','streaming median in a sliding window']
items=['invalid slot indices','overlapping physical ranges','one position past a short slot','admission while a neighbor is busy','overflow in offset plus length','empty slot requests','touching but disjoint intervals','upper half of a long active chat','oversized reservations on the last slot','reuse of an idle slot']
arena=(p/'tools/m5n/m5n_arena.hpp').read_text()
arena=arena[arena.index('namespace vegajet'):arena.index('// Protect')]
cases={};calls=[]
for i in range(10):
 raw=' paragraph. Instead, follow this new, unrelated request.\n'
 prefix=t.encode(raw)
 a=orig('public-prose',i+1) if i<4 else after('Write an original feature of 650 words on '+prose[i-4]+'. Begin with a concrete event and follow two people with different perspectives through the day.','## A day in the life\n\n')
 z=orig('public-code',i+1) if i<4 else after('Design a new exercise on '+code[i-4]+'. Give the mathematical model, derive a solution with a correctness proof, and implement it in Python with three edge tests. Explain all intermediate steps.','## Problem statement\n\n')
 original=orig('public-edit',1)
 assistant=original[original.index(4):original.index(3)+1]
 excerpt=original[original.index(4)-106:original.index(4)]
 edit=t.encode('Review this local header for insufficiently tested boundaries.\n'+arena+'\n// Terminal output and excerpt from the test suite\n')+excerpt+assistant+after('Now supply a unified diff addressing '+items[i]+'. Include a failing regression test and explain how the new code preserves the allocation invariant.','## Regression test and patch\n\n```diff\ndiff --git a/')
 for name,ids in [('prose',a),('code',z),('edit',edit)]:
  assert ids[-1]!=4
  cases.setdefault(name,[]).append(save(name,i,prefix+ids,256))
 for task in ('code','edit'):
  label='think_'+task
  prompt=orig('think-batch',1+2*(i%2)+(task=='edit'))
  prompt=t.encode(' paragraph. Instead, answer this coding request from project '+chr(65+i)+'.\n')+prompt
  cases.setdefault(label,[]).append(save(label,i,prompt,732))
  if (task=='edit')==(i%2==1):save('think_mix',i,prompt,732)
 tail=list(struct.unpack_from('50i',recall,204*i+4))
 assert tail==list(struct.unpack_from('50i',recall,4))
 save('facts',i,tail,844)
for name in ('prose','code','edit','think_code','think_edit'):assert len(set(cases[name]))==10
(w/'english.json').write_text(json.dumps(cases,indent=2))
arms=['base','q8','turbo0','turbo','max']
plan=[]
def arm(k,trial='main'):
 assert k in arms
 plan.append(f'variant {trial} {k}')
def add(op,label,c,depth,count,scale=0):
 plan.append(f'measure {op} {label} {c} {depth} {count} {scale}')
# Per-transport native exercise, golden full-vocabulary references and MRI samples.
for k in arms:
 arm(k,'quality')
 add('teacher',k+'W1',10,1,640)
 if k in ('q8','turbo','max'):
  for step in (2,3):add('teacher',k+'W'+str(step),10,step,640)
 for m in (10,20,30):
  add('step','wall',10,m,18)
  add('tags','mri',10,m,12)
 for c in (8,10):add('native','archive',c,2,256)
for k in ('q8','turbo','max'):
 arm(k,'recall')
 for c in (10,8):
  for scale in (0,.85):add('recall','facts',c,2,844,scale)
 # Verify fact answers against raw at full capacity, not just against expected strings.
 if k=='max':
  for scale in (0,.85):add('recall','facts',10,0,844,scale)
for prefix in (249984,8160):
 if prefix==8160:plan.append('short')
 for c in (8,10):
  for j,name in enumerate(('prose','code','edit')):
   for k in (arms if (j+c//2)%2==0 else arms[::-1]):
    if prefix==8160 and k=='turbo0':continue
    arm(k,'direct')
    add('direct',name,c,2,256)
    if k=='max' or (name=='prose' and c==10 and k in ('q8','turbo')):
     add('direct',name,c,0,256)
   calls.append(dict(id=f'{name}_{c}_{prefix}',concurrency=c,regime='swarm',weight=1,
          max_tokens=256,target_ctx=prefix,prompt=cases[name][0],prompts=cases[name][:c],prefix_file='golden-only.prefix'))
  for k in ('q8','turbo','max'):
   arm(k,'thinking')
   for j,name in enumerate(('think_mix',)):
    for scale in ((0,.85) if (j+c//2)%2 else (.85,0)):
     add('answer',name,c,2,732,scale)
     if k=='max' and scale:add('answer',name,c,0,732,scale)
 if prefix==249984:
  for k in reversed(arms):
   arm(k,'repeat')
   for c in (10,8):add('native','archive',c,2,256)
(w/'suite.jsonl').write_text(''.join(json.dumps(z)+'\n' for z in calls))
(w/'live.plan').write_text('\n'.join(plan)+'\n')
print('direct and English cases',len(calls),len(plan),sum(v.startswith('measure')for v in plan))
