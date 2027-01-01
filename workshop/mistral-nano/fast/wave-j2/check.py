"""Measured-gain eligibility for the fixed index, distinct from production quality gates.
Compare raw and replayed widths, require unchanged logits under matched shapes.
"""
import collections,json,hashlib,sys,re
from pathlib import Path
w=Path(__file__).resolve().parent
b=w.parent
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse,compare,stats,Tekken,TOKENIZER
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=json.loads((w/'wave.json').read_text())
name=d['name'];bank=b/d['bank']
evidence=[b/p for p in ('index/port-strict.log','index/port-iron.log','index/real1.log',
    'blockradix/gate.log','blockradix/survive.log','blockradix/shape1.log',
    'joint/dyn1/strict.log','joint/dyn1/iron.log','joint/dyn1-screen.log',
    'team/strip2/gate.log','joint/roll/iron.log','joint/roll1.log','joint/heads1.log',
    'bench/249984-batch-j2.f32','bench/249984-joint-j2w2.f32',name+'.log',name+'.jsonl',name+'.jsonl.vr',name+'.sha256')]
def gate(path,s,n):
    count=(b/path).read_text().count(s)
    assert count==n,(path,s,count,n)
gate('index/port-iron.log','5 of 5',1)
gate('index/port-strict.log','PASS(',5)
gate('index/real1.log','pairs=8118',1)
gate('blockradix/survive.log','18 of 18',1)
gate('blockradix/gate.log','PASS(',27)
gate('blockradix/shape1.log','pairs=5412',1)
gate('joint/dyn1/strict.log','PASS(<=40',28)
gate('joint/dyn1/iron.log','28 of 28',1)
gate('joint/dyn1-screen.log','median',33)
gate('team/strip2/gate.log','PASS(<=40',9)
gate('joint/roll/iron.log','9 of 9',1)
gate('joint/roll1.log','CPU/',9)
gate('joint/heads1.log','top2 exact per arm',4)
assert digest(bank/'long20_vj_m5n_parallel_select.co')==digest(b/'blockradix/shapes/v001.hsaco')
assert digest(bank/'long20_vj_m5n_long_select.co')==digest(b/'index/dynamic/v005.hsaco')
for obj in [*(b/'gates/work/dyn1').glob('*.co'),*(b/'gates/work/roll').glob('long20_roll[789].co')]:
    assert digest(obj)==digest(bank/obj.name)
gate('joint/slim/strict.log','PASS(<=40',11)
gate('joint/slim/iron.log','11 of 11',1)
gate('joint/slim/cpu.log','bit-exact',66)
for m in range(2,7):
    n=f'long20_slim{m}.co'
    assert digest(bank/n)==digest(b/'gates/work/slim'/n)
screens=[b/'joint/pmc/results'/f'slim{i}.log' for i in [0,1]]
assert sum(p.read_text().count('CPU/stock/slim+guards exact 41 pairs median us') for p in screens)==19
evidence.extend(screens+[b/'joint/slim'/f for f in ('iron.log','strict.log','cpu.log')])
if '--preflight' in sys.argv:
    print('PASS. Strict, Iron, oracle and Card 0 evidence and deployed object hashes.')
    raise SystemExit
assert digest(evidence[13])==digest(evidence[14]),'4x160 teacher logits changed for same width'
log=b/(name+'.log')
text=log.read_text()
test=parse(log)
replays=[]
for line in text.splitlines():
    if line.startswith('FAST_ARM '):replays.append(None)
    elif line.startswith('SAME_WIDTH '):
        assert replays[-1] is None
        replays[-1]=list(map(int,line.split()[1:]))
assert len(test)==len(replays)
elig={k:True for k in [d['base'],*d['specs']]}
rows=collections.Counter();v={};raw={};split=0
tok=Tekken(TOKENIZER);manifest=json.loads((b/'pi-fixture/manifest.json').read_text())
for j,a in enumerate(test):
    role,label=a['variant'].split('/')
    key=(a['stop'],a['name'],a['c'])
    if a['op']=='verify' and role=='fixed':
        v.setdefault((a['stop'],a['m']),{})[label]=[step[1] for step in a['steps']]
    if a['op']=='recall':
        for item in stats(a,tok,manifest):
            print('recall',key,label,item['i'],item['correct'],item['ordered'])
    if a['op']!='decode':continue
    for item in stats(a,tok,manifest):
        assert item['visible']==256,('nonvisible',key,label,item['i'],item['visible'])
    if not a['m']:
        raw[key]=a
        continue
    for x in compare(raw[key],a):
        r=test[j+1]
        assert r['op']=='reverse' and r['variant']==a['variant'],(key,label,'missing reverse')
        i=x['i']
        y=r['splits'][i]
        same=replays[j] is not None and replays[j][1:]==[255*a['c'],0]
        assert (x['at'],x['raw'],x['choice'])==(y['at'],y['choice'],y['raw'])
        near=(same and max(x['rank'],y['rank'])<=2 and min(x['gap'],y['gap'])>=0 and
              (max(x['gap'],y['gap'])<=.25 or min(x['gap'],y['gap'])<=.10))
        if any(r['results'][t]['ids']!=raw[key]['results'][t]['ids'] for t in range(a['c'])):near=False
        print('near' if near else 'REVIEW',key,i,role,label,x['at'],y['m'],x['m'],y['rank'],x['rank'],round(y['gap'],6),round(x['gap'],6),replays[j])
        if not near:elig[label]=False
        split+=1
    rows[label,a['c']]+=1
assert len(v)==45,len(v)
for k,x in v.items():assert len(x['copy'])==25 and x['copy']==x['strip'],k
for label in elig:
    for c in (1,2,4): assert rows[label,c]==(24 if label==d['base'] and c==1 else 12),rows
assert 'SAME_WIDTH_ERROR' not in text and 'RAW_REPLAY_ERROR' not in text
timed=re.findall('^DRAFT_TIMED (.*)$',text,re.M)
assert len(timed)==6 and all(t.split()[-1]=='0' for t in timed),timed
print('MEASURED 45 matched fixed and 4x160 logits byte equal, counts',dict(rows),'splits',split,'kernel and scheduler parity only',elig)
hashes={str(p):digest(p) for p in evidence+[Path(__file__)]}
for label,ok in elig.items():
    with open(w/(label+'.gate.json'),'x') as out:
        json.dump(dict(spec=label,bank=digest(bank/'SHA256SUMS'),correct=ok,compiler=True,files=hashes),out,indent=2)
