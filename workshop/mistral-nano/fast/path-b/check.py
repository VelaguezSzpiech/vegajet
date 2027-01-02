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
for p in (b/'wave-2/i8').glob('*.co'):
    assert digest(p)==digest(bank/p.name)==digest(b/'wave-2/screen'/p.name.removeprefix('long20_vj_m5n_')),p
def compare_modules():
    pick=w/'selection.json'
    chosen=json.loads(pick.read_text())
    assert chosen
    evidence.append(pick)
    before={p.name:digest(p) for p in (b/'bench-wave2').glob('*.co')}
    assert not set(chosen).intersection(before)
    for k,obj in chosen.items():
        assert obj['sha']==digest(w/obj['object'])
        assert list(sorted(obj['checks']))==['card','cpu','iron','strict']
        for cat,(path,phrase,n) in obj['checks'].items():
            assert phrase and n>=1
            gate('path-b/'+path,phrase,n)
    wanted={**before,**{k:x['sha'] for k,x in chosen.items()}}
    assert wanted=={p.name:digest(p) for p in bank.glob('*.co')}
    gate('path-b/poll-bench.log','21 polls, 0 bad')
compare_modules()
assert digest(bank/'long20_vj_m5n_packed_score_coarse.co') ==digest(w/'score/pack/current.co')
gate('path-b/score/packed-strict.log','PASS(<=40')
gate('path-b/score/iron.log','1 of 1')
gate('path-b/score/cpufull.log','CPU_SMOKE PASS')
gate('path-b/score/flush.log','1 of 1')
gate('path-b/heat-test.log','m5n heat: PASS')
for rows in (4,8,12):
    gate('path-b/score/cut-%d.log'%rows,'SIM_PARITY PASS',2)
    gate('path-b/results/keycut-%d.log'%rows,'PARITY=PASS',4)
if '--preflight' in sys.argv:
    print('PASS. Strict, Iron, oracle and paired silicon evidence. Deployed object hashes match both builds.')
    raise SystemExit
log=b/(name+'.log');text=log.read_text()
evidence+=[log,b/(name+'.jsonl'),b/(name+'.jsonl.vr'),b/(name+'.sha256')]
assert 'SAME_WIDTH_ERROR' not in text and 'RAW_REPLAY_ERROR' not in text and '0 errors' in text
kind=low=None
for line in text.splitlines():
    if line.startswith("FAST_EXCHANGE "):kind=line.split()[1]
    if line.startswith("FAST_LOW "):low=int(line.split()[1])
    if line.startswith("FAST_VARIANT "):assert d['arms'][line.split()[2]][:2]==[kind,low]
baseline=b/'bench/249984-diff-scalar-w1.f32'
i8baseline=b/'bench/249984-turbo-w2c-m8.f32'
evidence+=[baseline,i8baseline,b/'jointWave1.log',b/'jointWave2c.log',b/'pi-fixture/manifest.json']
with (w/'quality.log').open('x') as f:
    for m in ['1','4','8','12','i8-m8']:
        q8='i8' not in m
        new=b/'bench'/('249984-'+name+('-m' if q8 else '-')+m+'.f32')
        ref=baseline if q8 else i8baseline
        # Width-dependent write order. trace() rejects missing, duplicate and out-of-range keys.
        scores,order=trace(ref,4)
        other,idx=trace(new,4)
        same=all(np.isfinite(scores[i]).all() and
                 np.array_equal(scores[i].view(np.uint32),other[j].view(np.uint32))
                 for i,j in zip(order,idx))
        if not same:
            print('DIFFERENCE',m,compare((scores,order),(other,idx),np.argmax(scores,axis=1)[order].astype('<i4')),file=f,flush=True)
        assert same,(m,new,ref)
        print(new.name,ref.name,'full-vocabulary top1=640/640 KL=0 max_abs=0 lane/step byte identical PASS',file=f)
        evidence.append(new)
evidence.append(w/'quality.log')
test=parse(log); v={};raw={};passed={k:True for k in [d['base'],*d['specs']]}
seen=set();facts={};rows=collections.Counter();cumulative=0
tok=Tekken(TOKENIZER);manifest=json.loads((b/'pi-fixture/manifest.json').read_text())
for a in test:
    role,label=a['variant'].split('/')
    key=(a['stop'],a['name'],a['c'])
    if a['op']=='verify':
        v.setdefault((a['stop'],a['m']),{})[label]=[step[1] for step in a['steps']]
    if a['op']=='recall':
        assert label in ('pathb','int8b')
        for item in stats(a,tok,manifest):
            print('recall',key,label,item['i'],item['correct'],item['ordered'],item['expected'],item['found'])
            assert item['correct']==3
            seen.add((label,a['stop'],a['c'],a['m'],item['i']))
        answers={i:(r['lane'],tuple(r['ids'])) for i,r in a['results'].items()}
        assert set(answers)==set(range(a['c']))
        assert len({lane for lane,ids in answers.values()})==a['c']
        if not a['m']:facts[label,key]=answers
        else:assert facts[label,key]==answers
    if a['op']!='decode':continue
    for item in stats(a,tok,manifest):
        assert item['visible']==256 and item['reasoning']==0
    if not a['m']:raw[key]=a;continue
    rows[label]+=a['c']
    assert len(a['results'])==a['c']
    for i,x in a['results'].items():
        y=raw[key]['results'][i]
        assert len(x['ids'])==len(y['ids'])==256 and x['ids']==y['ids'],(key,label,i)
        cumulative+=255
assert set(rows)==set(passed) and len(raw)==18 and len(v)==48 and len(seen)==24
def prior(logname,variant):
    return {(a['stop'],a['m']):[p[1] for p in a['steps']] for a in parse(b/(logname+'.log')) if a['op']=='verify' and a['variant']=='fixed/'+variant}
oldq=prior('jointWave1','fast')
oldi=prior('jointWave2c','turbo')
for key,x in v.items():
    assert len(x['fast'])==25 and oldq[key]==x['fast']==x['pathb'],key
    if key[1] in (1,4,8,12):assert oldi[key]==x['int8b'],key
print('MEASURED 48 matched fixed width cases vs Q8, 12 vs INT8, 640 frozen positions, decode counts',dict(rows),'exact decode tokens',cumulative,passed)
hashes={str(p):digest(p) for p in evidence}
for label,ok in passed.items():
    with open(w/(label+'.gate.json'),'x')as out:
        json.dump(dict(spec=label,bank=digest(bank/'SHA256SUMS'),correct=ok,compiler=True,files=hashes),out,indent=2)
