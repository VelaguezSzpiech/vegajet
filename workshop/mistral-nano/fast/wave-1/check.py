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
if '--preflight'   in sys.argv:
    print('PASS. Strict, Iron, oracle and Card 0 evidence and deployed object hashes.')
    raise SystemExit
log=b/(name+'.log');text=log.read_text()
evidence+=[log,b/(name+'.jsonl'),b/(name+'.jsonl.vr'),b/(name+'.sha256')]
assert 'SAME_WIDTH_ERROR' not in text and 'RAW_REPLAY_ERROR' not in text and '0 errors' in text
teacher=b/'bench/249984-batch-j2.f32'
candidate=b/'bench/249984-fast-w1-m8.f32'
assert digest(teacher)==digest(candidate)
scalar=b/'bench/249984-diff-scalar-w1.f32'
ref=b/'bench/249984-diff-scalar-d4.f32'
for n,reference in [(4,'diff-batch-d4'),(8,'batch-w2-d4'),(12,'batch-w3-d4')]:
    old=b/('bench/249984-'+reference+'.f32')
    new=b/f'bench/249984-fast-w1-m{n}.f32'
    assert digest(new)==digest(old),n
    evidence+=[old,new]
assert digest(scalar)==digest(ref)
evidence+=[scalar,ref,teacher,candidate,b/'joint/rotation.json',b/'pi-fixture/manifest.json']
test=parse(log);v={};raw={};passed={k:True for k in [d['base'],*d['specs']]}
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
    if a['op']!='decode':continue
    for item in stats(a,tok,manifest):
        assert item['visible']==256 and item['reasoning']==0
    if not a['m']:raw[key]=a;continue
    rows[label]+=a['c']
    for i,x in a['results'].items():
        diff=[j for j,(u,z) in enumerate(zip(x['ids'],raw[key]['results'][i]['ids'])) if u!=z]
        if diff:
            print('MISMATCH',key,role,label,i,diff[0],a['splits'].get(i))
            passed[label]=False
        else:cumulative+=255
assert set(rows)==set(passed) and len(raw)==18
assert len(v)==48,len(v)
for key,x in v.items():assert len(x['copy'])==25 and x['copy']==x['fast'],key
print('MEASURED 48 matched fixed width cases, 640 unchanged frozen-batch full-vocabulary rows, counts',dict(rows),'exact decode tokens',cumulative,passed)
hashes={str(p):digest(p) for p in evidence}
for label,ok in passed.items():
    with open(w/(label+'.gate.json'),'x')as out:
        json.dump(dict(spec=label,bank=digest(bank/'SHA256SUMS'),correct=ok,compiler=True,files=hashes),out,indent=2)
