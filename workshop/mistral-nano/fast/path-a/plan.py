"""One resident study. Fixed input benchmark, real TTA, mixed row isolation, and frozen logits."""
from pathlib import Path
import array,json,sys,re,collections
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from nano import Tekken,TOKENIZER,encode
w=Path(__file__).resolve().parent;b=w.parent
manifest=json.loads((b/'pi-fixture/manifest.json').read_text())
tok=Tekken(TOKENIZER); assert [tok.special[q] for q in ['[THINK]','[/THINK]']]==[34,35]
def tail(turns):
 messages=[manifest['system']]+[{'role':('user' if i%2==0 else 'assistant'),'content':('\n' if not i else '')+text} for i,text in enumerate(turns)]
 seq=encode(tok,messages,'low')
 pre=encode(tok,[manifest['system'],{'role':'user','content':'\n'}],'low')[:-1]
 assert seq[:len(pre)]==pre and seq[-1]==tok.special['[/INST]']
 return array.array('i',seq[len(pre):])
jobs=[
['Write a Python function compact_ranges(ids) that converts sorted unique integer IDs to a list of inclusive (start, end) tuples for consecutive runs. Handle empty input and a single ID. Return only the function and two example assertions in a Python code block.'],
['I need a minimal change in a Python 3 pagination helper.','Please send the function and the failing test output.',"""In paging.py:
def page_count(n, size):
    return n // size + 1
$ pytest -q
FAILED test_pages - assert page_count(20, 10) == 2  # got 3
Fix the off-by-one for nonnegative n and positive size with integer arithmetic. Return only a unified diff, including the zero-items case in a new assertion in test_pages.py."""],
['Implement stable_unique(items) in Python. Return the first occurrence of each hashable item in input order. Input may be a generator. Include two assertions covering duplicate and empty inputs. Return only a Python code block.'],
['Please patch a time range check in our Python reservation service.','I need the relevant code and one failing test.',"""In calendar_slot.py:
def overlaps(a, b, c, d):
    return a <= d and c <= b
$ pytest -q
FAILED test_adjoining - overlaps(10, 15, 15, 17) returned True.
All intervals have positive length and are half-open. Give only a unified diff fixing the boundary and adding one regression test in test_slot.py."""]
]
(w/'questions.json').write_text(json.dumps(jobs,indent=2))
for kind,index in [('think-code',[0]),('think-edit',[1]),('think-batch',[0,1,2,3])]:
 for i,j in enumerate(index):
  data=tail(jobs[j])
  assert len(data)+820<=1024,(len(data),j)
  p=b/'bench'/f'{kind}.{i+1}.ids'
  if p.exists(): assert p.read_bytes()==data.tobytes()
  else:p.write_bytes(data.tobytes())
name='jointPathA'+(sys.argv[1] if len(sys.argv)>1 else '')
assert re.fullmatch('jointPathA[a-z0-9]*',name)
modes={'fast':('q8',0),'turbo':('int8',0),'max':('int8',100)}
depth={1:7,2:3,4:3}
lines=[]
def line(*a):lines.append(' '.join(map(str,a)))
def arm(which,scale,role='timed',mask=0):
 transport,cap=modes[which]
 line('transport',transport);line('mass',cap,0);line('low',3523);line('concise',scale,mask)
 line('variant',role,which+('mix' if mask else 'on' if scale else 'off'),16384,3938)
def organic(which,c,job):
 order=(0,.85) if (c+int(job=='think-edit')+int(stop==249984))%2 else (.85,0)
 for k in (0,depth[c]):
  for scale in order if not k else order[::-1]:
   arm(which,scale,'draft' if k else 'raw')
   line('answer',job,c,k,820 if stop==1047552 else 1536,0)
def reference(which):
 arm(which,0,'quality');line('teacher',name+'-'+which+'-m8',4,2,160,0)
line('pairs',1)
for stop in (8192,249984,1047552):
 line('load',stop);line('layers',15);line('suite','original')
 if stop==249984:
  for which in modes:reference(which)
 if stop>8192:
  c=4 if stop==249984 else 2
  for which in modes:
   for k in (0,depth[c]):
    arm(which,.85,'facts');line('recall',f'facts{stop}',c,k,256,0)
 if stop==8192:
  for m in (1,4,8,12):
   for j,scale in enumerate((0,.85,.85,0)):
    arm('fast',scale,'fixed'+str(j))
    line('verify','lowrank',1,m,36,0)
 organic('fast',1,'think-code')
 organic('fast',1,'think-edit')
 organic('turbo',2,'think-batch')
 if stop!=1047552:
  organic('max',4,'think-batch')
 if stop==8192:
  for k in (0,3):
   arm('turbo',.85,'mixed',1)
   line('answer','think-batch',2,k,1536,0)
 if stop==249984:
  line('suite','public')
  for which,c in [('fast',1),('turbo',2)]:
   for kind in ('prose','code','edit'):
    for k in [0,depth[c]]:
     arm(which,0,'direct')
     line('decode',kind,c,k,256,0)
p=b/'bench'/(name+'.plan');p.write_text('\n'.join(lines)+'\n')
(w/'wave.json').write_text(json.dumps(dict(name=name,bank="bench-path-a",plan=name+'.plan',arms=modes),indent=2))
print(p,collections.Counter(x.split()[0] for x in lines))
