"""One-load quality and paired execution receipts. Never relax for a failed arm."""
import collections,json,hashlib,sys,re,copy
from pathlib import Path
w=Path(__file__).resolve().parent
b=w.parent
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse,stats,Tekken,TOKENIZER
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=json.loads((w/'wave.json').read_text())
name=d['name'];bank=b/d['bank']
evidence=[Path(__file__),w/'wave.json',bank/'SHA256SUMS']
def gate(path,s,n=1):
    p=b/path
    assert p.read_text().count(s)>=n,(path,s,n)
    evidence.append(p)
gate('index/port-iron.log','5 of 5')
gate('index/port-strict.log','PASS(',5)
gate('blockradix/survive.log','18 of 18')
gate('blockradix/gate.log','PASS(',27)
gate('blockradix/shape1.log','pairs=5412')
gate('joint/dyn1/strict.log','PASS(<=40',28)
gate('joint/dyn1/iron.log','28 of 28')
gate('joint/open4/iron.log','11 of 11')
gate('joint/open4/compile.log','PASS(<=40',3)
gate('joint/open4/follow.compile.log','PASS(<=40',8)
gate('joint/open4/probes2.log','CPU/stock/open+gate+router+guards exact',8)
gate('joint/csafe/compile.log','PASS(<=40',2)
gate('joint/csafe/iron.log','2 of 2')
gate('joint/pmc/results/neon1.log','bitwise PASS',3)
gate('joint/pmc/results/chunk1.log','PASS nh=',14)
gate('suffix/wide-tests.log','728 rollback boundaries')
gate('wave-d4/quality.log','top1=640/640 KL=0 peak=0 max_abs=0 PASS',6)
gate('wave-d4/visible.log','vis 256 diff 0',9)
for i in range(2,9):
    module=f"long20_open{i}.co"
    assert digest(bank/module)==digest(b/'gates/work/open4'/module)
assert digest(bank/'long20_lowdown4.co')==digest(b/'joint/csafe/low.co')
assert digest(bank/'long20_vj_m5n_parallel_select.co')==digest(b/'blockradix/shapes/v001.hsaco')
assert not any('w4' in p.name for p in bank.glob('*.co') if 'row' not in p.name and 'lowdown' not in p.name)
gate('joint/solo/iron-abi.log','12 of 12')
gate('joint/solo/dynamic.log','PASS(<=40',6)
gate('joint/solo/loops.log','lds2 PASS')
gate('joint/pmc/results/soloA.log','exact 41 pairs',8)
gate('joint/pmc/results/soloGate.log','exact 41 pairs',2)
assert digest(bank/'long20_solo.co')==digest(b/'joint/solo/lds2.co')
for f,artifact in [('stageone','stage1'),('quick','quick'),('recur','recur'),('lowlat','lat4round')]:
    module='long20_'+f+'.co'
    assert digest(bank/module)==digest(b/'gates/work'/artifact/module)
for loc,strict in [('recur','compile2.log'),('stageone','gate.log'),('scalar','compile2.log'),('latent/test','strict.log')]:
    gate('joint/'+loc+'/iron.log','1 of 1')
    gate('joint/'+loc+'/'+strict,'PASS(<=40')
gate('joint/pmc/results/quickrow.log','EXACT S+Y+conv',2)
gate('joint/pmc/results/stage1.log','rings vs CPU byte-wise PASS',3)
gate('joint/pmc/results/latf32.log','guards PASS',3)
gate('joint/pmc/results/recurr64.log','EXACT S+Y+conv',3)

import numpy as np
from teacher_gate import trace,compare
gate("wave-2/iron4.log","3 of 3")
gate("wave-2/iron8.log","1 of 1")
gate("wave-2/i8check5.log","PASS(<=40",3)
gate("wave-2/i8check.log","24   46     68    0  11656")
gate("wave-2/all.log","PASS INT8 latent and full rows, M1..30")
gate("wave-2/mixed.log","PASS INT8 latent and full rows, M1..30")
gate("wave-2/screen/local.log","guards PASS",12)
gate("wave-2/screen/experts/run.log","bitwise PASS",3)
gate("joint/pmc/results/turboexchange.log","guards PASS 51 pairs",12)
gate("joint/pmc/results/turboexchange.log","bitwise PASS",3)
gate("wave-2/poll-bench-wave2.log","21 polls, 0 bad")
gate("wave-2/poll-candidate-turbo.log","21 polls, 0 bad")
gate("wave-1/quality.log","640/640 KL=0",4)
for p in (b/'candidate-turbo').glob("*.co"):
    assert digest(p)==digest(bank/p.name),p
for p in (b/'candidate-q8').glob("*.co"):
    assert digest(p)==digest(bank/p.name),p
for p in (w/'i8').glob('*.co'):
    assert digest(p)==digest(bank/p.name)==digest(w/'screen'/p.name.removeprefix('long20_vj_m5n_')),p
if '--preflight' in sys.argv:
    print('PASS. Strict, Iron, oracle and Card 0 evidence. Deployed object hashes match both builds.')
    raise SystemExit
log=b/(name+'.log');text=log.read_text()
evidence+=[log,b/(name+'.jsonl'),b/(name+'.jsonl.vr'),b/(name+'.sha256')]
assert 'SAME_WIDTH_ERROR' not in text and 'RAW_REPLAY_ERROR' not in text and '0 errors' in text
kind=None
for line in text.splitlines():
    if line.startswith("FAST_EXCHANGE "):kind=line.split()[1]
    if line.startswith("FAST_VARIANT "):assert d['arms'][line.split()[2]][0]==kind
baseline=b/'bench/249984-diff-scalar-w1.f32'
exact=b/'bench/249984-exact-scalar-d4.f32'
evidence+=[baseline,exact,b/'jointWave1.log',b/'pi-fixture/manifest.json',b/'joint/rotation.json']
qok=True
with (w/'quality.log').open('w') as f:
    for source in (baseline,exact):
        teacher=trace(source,4); scores,order=teacher
        truth=np.argmax(scores,axis=1)[order].astype('<i4')
        assert truth.shape==(640,)
        for m in (1,4,8,12):
            other=b/f'bench/249984-turbo-w2c-m{m}.f32'
            if source==baseline:evidence.append(other)
            top,kl,peak,mx=compare(teacher,trace(other,4),truth)
            ok=top>=630 and kl<=.005
            if source==baseline:qok &= bool(ok)
            print(source.stem,other.stem,f'top1={top}/640 KL={kl:.10g} peak={peak:.9g} max_abs={mx:.9g}',('PASS' if ok else 'FAIL') if source==baseline else 'INDEX DIAGNOSTIC',file=f,flush=True)
    ref=trace(b/'bench/249984-turbo-w2c-m1.f32',4)
    scores,order=ref
    for m in (4,8,12):
        top,kl,peak,mx=compare(ref,trace(b/f'bench/249984-turbo-w2c-m{m}.f32',4),np.argmax(scores,axis=1)[order].astype('<i4'))
        print('Turbo M1 vs M',m,top,kl,mx,file=f)
        qok &= bool(top==640 and mx==0 and kl==0)
print((w/'quality.log').read_text())
evidence.append(w/'quality.log')
test=parse(log); v={};raw={};passed={'fast':True,'turbo':qok}
qraw={(a['stop'],a['name'],a['c']):a for a in parse(b/'jointWave1.log') if a['op']=='decode' and not a['m']}
assert len(qraw)==18
seen=[];rc={};checked=collections.Counter()
rows=collections.Counter();cumulative=0
tok=Tekken(TOKENIZER);manifest=json.loads((b/'pi-fixture/manifest.json').read_text())
rotation=json.loads((b/'joint/rotation.json').read_text())
for a in test:
    role,label=a['variant'].split('/')
    key=(a['stop'],a['name'],a['c'])
    if a['op']=='verify' and role=='fixed':
        v.setdefault((a['stop'],a['m']),{})[label]=[step[1] for step in a['steps']]
    if a['op']=='recall':
        mf=manifest
        if a['name'] in rotation:
            mf=copy.deepcopy(manifest)
            lanes=manifest['checkpoints'][str(a['stop'])]['lanes']
            mf['checkpoints'][str(a['stop'])]['lanes']={str(i+1):lanes[str(t)] for i,t in enumerate(rotation[a['name']])}
        for item in stats(a,tok,mf):
            print('recall',key,label,a['exact'],item['i'],item['correct'],item['ordered'],item['expected'],item['found'])
            if a['name']=='facts'+str(a['stop']) and (a['stop']==249984 or a['c']<=2) and item['correct']!=3:
                passed[label]=False

            assert label=='turbo'
            seen.append((a['stop'],a['c'],a['m'],item['i']))
        # A completed request can be emitted before a lower-numbered peer.
        # Compare *each* request, its physical lane and all IDs, including EOS.
        answers={i:(r['lane'],tuple(r['ids'])) for i,r in a['results'].items()}
        assert set(answers)==set(range(a['c']))
        assert len({lane for lane,ids in answers.values()})==a['c']
        print('MEASURED completion order',key,a['m'],list(answers))

        if not a['m']:rc[key]=answers
        elif answers!=rc[key]:passed[label]=False;print("Recall parity mismatch",key)
    if a['op']!='decode':continue
    for item in stats(a,tok,manifest):
        assert item['visible']==256 and item['reasoning']==0
    if not a['m']:raw[key]=a;continue
    rows[label]+=a['c']
    control=qraw if label=='fast' else raw
    for i,x in a['results'].items():
        target=control[key]['results'][i]['ids']
        assert len(target)==len(x['ids'])==256
        diff=[j for j,(u,z) in enumerate(zip(x['ids'],target)) if u!=z]
        if diff:
            print('MISMATCH',key,role,label,i,diff[0],a['splits'].get(i))
            passed[label]=False
        else:cumulative+=255;checked[label]+=255
assert set(rows)==set(passed) and len(raw)==18 and set(qraw)==set(raw)
assert len(v)==48 and len(set(seen))==12
prior={(a['stop'],a['m']):[p[1] for p in a['steps']] for a in parse(b/'jointWave1.log') if a['op']=='verify' and a['variant']=='fixed/fast'}
for key,x in v.items():
    assert len(x['fast'])==len(x['turbo'])==25 and prior[key]==x['fast'],key
print('MEASURED 48 matched fixed width cases vs Q8, Turbo differing steps counted separately',sum(a!=z for x in v.values() for a,z in zip(x['fast'],x['turbo'])),'counts',dict(rows),'exact decode tokens',cumulative,dict(checked),passed)
hashes={str(p):digest(p) for p in evidence}
for label,ok in passed.items():
    with open(w/(label+'.gate.json'),'x')as out:
        json.dump(dict(spec=label,bank=digest(bank/'SHA256SUMS'),correct=ok,compiler=True,files=hashes),out,indent=2)
