"""One resident packet bank. Compare each routing policy to its own raw answers and frozen Q8."""
import collections,json,hashlib,sys,re,subprocess
from pathlib import Path
w=Path(__file__).resolve().parent
b=w.parent
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse,stats,Tekken,TOKENIZER
from teacher_gate import trace,compare
import numpy as np
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=json.loads((w/'wave.json').read_text())
name=d['name'];bank=b/d['bank']
evidence=[Path(__file__),w/'wave.json',bank/'SHA256SUMS',b/'bench'/d['plan'],b/'bench-path-b/SHA256SUMS',b/'path-b/pathb.gate.json']
def gate(p,s,n=1):
    assert p.read_text().count(s)>=n,(p,s,n)
    evidence.append(p)
gate(w/'poll-bench.log','21 polls, 0 bad')
gate(w/'gate/new.log','5 of 5')
gate(w/'results/mass05.log','PAIRED M=',48)
gate(w/'results/mass05.log','EXPERT PASS',60)
gate(w/'results/mass05.log','QUICK PASS',9)
gate(w/'bench/one.log','QUICK PASS',9)
for i in [1,2,3,4,6,8,10,12,16,17,20,24,30]:
    gate(w/f'bench/sim{i}.log','ROUTE PASS',5)
orig={p.name:digest(p) for p in (b/'bench-path-b').glob('*.co')}
for k in ['tail','quick','group4','group8','pick']:
    p=w/'bench'/(k+'.hsaco')
    gate(p.with_suffix('.gate'),'PASS(<=40')
    assert digest(p)==digest(w/'gate/work/modules'/(k+'.co'))
    orig['long20_tail'+('' if k=='tail' else k)+'.co']=digest(p)
assert orig=={p.name:digest(p) for p in bank.glob('*.co')}
subprocess.run(['sha256sum','-c','--quiet','screen.sha256'],cwd=w/'bench',check=True)
subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=bank,check=True)
subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=b/'bench-path-b',check=True)
if '--preflight' in sys.argv:
 print('PASS 5/5 strict + Iron, forecast, scalar and packed Card 0 oracle, poll, exact Track 1 bank + five gated modules')
 raise SystemExit
log=b/(name+'.log');text=log.read_text()
evidence+=[log,b/(name+'.jsonl'),b/(name+'.jsonl.vr'),b/(name+'.sha256')]
assert 'SAME_WIDTH_ERROR' not in text and 'RAW_REPLAY_ERROR' not in text and '0 errors' in text
kind=low=budget=None
for line in text.splitlines():
    if line.startswith("FAST_EXCHANGE "):kind=line.split()[1]
    if line.startswith("FAST_LOW "):low=int(line.split()[1])
    if line.startswith("FAST_MASS "):budget=list(map(int,line.split()[1:]))
    if line.startswith("FAST_VARIANT "):
        _,_,label,length,flags=line.split()
        assert length=='16384' and d['arms'][label]==[kind,low,int(flags),*budget]
tele=[json.loads(line) for line in (b/(name+'.jsonl')).read_text().splitlines()]
v=[float(l.split()[1])for l in (b/(name+'.jsonl.vr')).read_text().splitlines()]
assert max(v)<126 and max(max(t[1]) for t in tele)<=30.2 and max(z[1] for t in tele for z in t[2].values())<=71
cools=[l.split() for l in text.splitlines() if l.startswith('TURN_READY')]
pauses=list(map(float,re.findall('thermal pause_ms=([0-9.]+)',text)))
assert all(float(t[2])<=118 for t in cools) and len(pauses)==len(cools)>0 and max(pauses)==0
for cmd,p in [(['ras-check'],'post.ras'),(['joint/final-health','path-c'],'health.log')]:
    with (w/p).open('w') as f:subprocess.run(['python3','-IB',*cmd],cwd=b,stdout=f,check=True)
    evidence.append(w/p)
print((w/'health.log').read_text())
baseline=b/'bench/249984-diff-scalar-w1.f32'
i8baseline=b/'bench/249984-turbo-w2c-m8.f32'
evidence+=[baseline,i8baseline,b/'jointPathB.log',b/'pi-fixture/manifest.json']
passed={s:True for s in d['arms']}
ref=trace(baseline,4)
truth=np.argmax(ref[0],axis=1)[ref[1]].astype('<i4')
qa={}
def same(x,y):
    return all(np.array_equal(x[0][i].view('u4'),y[0][j].view('u4')) for i,j in zip(x[1],y[1],strict=True))
with (w/'quality.log').open('x') as out:
    for label in passed:
        def logits(m):
            p=b/'bench'/f'249984-{name}-{label}-m{m}.f32'
            evidence.append(p)
            return trace(p,4)
        scores=logits(8)
        hits,kl,peak,err=compare(ref,scores,truth)
        ok=kl<=.012
        cross=None
        if label=='turbo':
            cross=same(trace(i8baseline,4),scores)
            ok=hits>=630 and kl<=.005 and cross
        elif label in d['specs']:
            cross=same(logits(1),scores)
            ok &= cross
        qa[label]=dict(matches=hits,KL=kl,peak=peak,max_abs=err,exact_match=cross,quality=ok)
        print(label,qa[label],file=out,flush=True)
        passed[label]=ok
evidence.append(w/'quality.log')
test=parse(log); v={};raw={}
seen=set();facts={};rows=collections.Counter();cumulative=collections.Counter();failed=collections.Counter()
tok=Tekken(TOKENIZER);manifest=json.loads((b/'pi-fixture/manifest.json').read_text())
for a in test:
    role,label=a['variant'].split('/')
    key=(label,a['stop'],a['name'],a['c'])
    if a['op']=='verify':
        assert 'median_ms' in a and len(a['steps'])==25
        v.setdefault((a['stop'],a['m']),{})[label]=[step[1] for step in a['steps']]
    if a['op'] not in ['recall','decode']:continue
    scores=stats(a,tok,manifest)
    answers={i:(r['lane'],tuple(r['ids'])) for i,r in a['results'].items()}
    assert set(answers)==set(range(a['c']))
    assert len({lane for lane,ids in answers.values()})==a['c']
    if a['op']=='recall':
        for item in scores:
            print('recall',key,item['i'],item['correct'],item['ordered'],item['expected'],item['found'])
            if item['correct']!=3:passed[label]=False
            seen.add((label,a['stop'],a['c'],a['m'],item['i']))
        if not a['m']:facts[key]=answers
        elif facts[key]!=answers:
            print('RECALL REPLAY FAIL',key)
            passed[label]=False
        continue
    for item in scores:
        if item['visible']!=256 or item['reasoning']!=0:
            print('VISIBILITY FAIL',key,item['visible'],item['reasoning'])
            passed[label]=False
    if not a['m']:raw[key]=answers;continue
    rows[label]+=a['c']
    for i,(_,ids) in answers.items():
        greedy=raw[key][i][1]
        assert len(ids)==len(greedy)==256
        if ids!=greedy:
            print('DIFFERENCE',key,i,next(j for j in range(256)if ids[j]!=greedy[j]))
            passed[label]=False
            failed[label]+=1
        cumulative[label]+=255
assert set(rows)==set(passed) and len(raw)==56 and len(v)==30 and len(seen)==36
oldi={(a['stop'],a['m']):[p[1] for p in a['steps']]for a in parse(b/'jointPathB.log')if a['op']=='verify' and a['variant']=='compat/int8b'}
for key,x in v.items():
    assert set(x)=={'turbo','tail8','tail10'}
    if key in oldi:assert oldi[key]==x['turbo'],key
for label in passed:
    qa[label].update(tokens=cumulative[label],chats=rows[label],divergent=failed[label],passed=passed[label])
    print('MEASURED',label,qa[label])
(w/'outcomes.json').write_text(json.dumps(qa,indent=2))
evidence.append(w/'outcomes.json')
hashes={str(p):digest(p) for p in evidence}
for label,ok in passed.items():
    with open(w/(label+'.gate.json'),'x')as out:
        json.dump(dict(spec=label,bank=digest(bank/'SHA256SUMS'),correct=ok,compiler=True,files=hashes),out,indent=2)
