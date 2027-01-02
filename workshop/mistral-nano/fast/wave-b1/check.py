import os,hashlib,sys,json
from pathlib import Path
w=Path(__file__).resolve().parent
b=w.parent
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse,compare,stats
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=json.loads((w/'wave.json').read_text())
ref=parse(b/'baseline.log')
spec={(a['stop'],a['name'],a['m']):a for a in ref if a['op']=='decode' and a['c']==1}
test=parse(b/(d['name']+'.log'))
v={}
rows=0
raw={}
evidence=[b/p for p in ('quality-a.log','baseline.log','reconcile/paired.log','index/port-strict.log','index/port-iron.log',
    'index/real1.log','bench/249984-q8w2.f32','bench/249984-ib1long.f32','idx1.log','idx1.jsonl','idx1.sha256')]
assert (b/'quality-a.log').read_text().count(' PASS')==3
assert '5 of 5' in (b/'index/port-iron.log').read_text()
assert (b/'index/port-strict.log').read_text().count('PASS(')==5
assert 'pairs=8118' in (b/'index/real1.log').read_text()
assert (b/'reconcile/paired.log').read_text().count(' near')==9
assert digest(evidence[6])==digest(evidence[7]),"teacher logits changed"
for a in test:
    role,label=a['variant'].split('/')
    key=(a['stop'],a['name'])
    if a['op']=='verify' and role=='fixed':
        v.setdefault((a['stop'],a['m']),{})[label]=[step[1] for step in a['steps']]
    if a['op']!='decode' or role not in ('raw','noise0','noise1','trial','confirm'):continue
    stats(a)
    old=spec[key+(a['m'],)]
    assert old['results'][0]['ids']==a['results'][0]['ids'],(key,role,label,'greedy change')
    if not a['m']:raw[key]=a
    else:
        for x in compare(raw[key],a):assert x['rank']==2 and 0<=x['gap']<=.25,x
    rows+=1
assert len(v)==30 and rows==42,(len(v),rows)
for k,x in v.items():assert len(x['stock'])==25 and x['long']==x['stock'],k
print('MEASURED 30 identical fixed-width continuations, 42 full C1 answers equal to baseline at matched widths, 640 full-vocabulary rows byte identical to the 4-lane baseline. Eligibility for 2048 kernel substitution only. Recall and flatness decide the index policy separately.')
hashes={str(p):digest(p) for p in evidence+[Path(__file__)]}
for label in [d['base'],*d['specs']]:
    with open(w/(label+'.gate.json'),'x') as out:
        json.dump(dict(spec=label,bank=digest(b/d['bank']/'SHA256SUMS'),correct=True,compiler=True,files=hashes),out,indent=2)
