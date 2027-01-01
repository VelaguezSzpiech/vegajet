"""Numerical gate for substituting identical index kernels and greedy schedulers.
Recall and context growth are reported separately and remain mandatory for the
production index. Use the actual raw answers and inspect both sets of logits.
"""
from pathlib import Path
import collections,json,hashlib,sys
w=Path(__file__).resolve().parent
b=w.parent
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse,compare,stats
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=json.loads((w/'wave.json').read_text())
name=d['name'];bank=b/d['bank']
evidence=[b/p for p in ('quality-a.log','index/port-strict.log','index/port-iron.log',
    'index/real1.log','blockradix/gate.log','blockradix/survive.log','blockradix/shape1.log',
    'bench/249984-q8w2.f32','bench/249984-ib2slab.f32',name+'.log',name+'.jsonl',name+'.sha256')]
assert (b/'quality-a.log').read_text().count(' PASS')==3
assert '5 of 5' in (b/'index/port-iron.log').read_text()
assert (b/'index/port-strict.log').read_text().count('PASS(')==5
assert 'pairs=8118' in (b/'index/real1.log').read_text()
assert '18 of 18' in (b/'blockradix/survive.log').read_text()
assert (b/'blockradix/gate.log').read_text().count('PASS(')==27
assert 'pairs=5412' in (b/'blockradix/shape1.log').read_text()
assert digest(bank/'long20_vj_m5n_parallel_select.co')==digest(b/'blockradix/shapes/v001.hsaco')
assert digest(bank/'long20_vj_m5n_long_select.co')==digest(b/'index/dynamic/v005.hsaco')
assert digest(evidence[7])==digest(evidence[8]),"4x160 teacher logits changed"
test=parse(b/(name+'.log'))
v={}
rows=collections.Counter()
eligible={k:True for k in [d['base'],*d['specs']]}
raw={}
split=0
for j,a in enumerate(test):
    role,label=a['variant'].split('/')
    key=(a['stop'],a['name'],a['c'])
    if a['op']=='verify' and role=='fixed':
        v.setdefault((a['stop'],a['m']),{})[label]=[step[1] for step in a['steps']]
    if a['op']!='decode':continue
    stats(a)
    if not a['m']:
        raw[key]=a
        continue
    for x in compare(raw[key],a):
        r=test[j+1]
        assert r['op']=='reverse' and r['variant']==a['variant'],(key,label,'missing reverse')
        i=x['i']
        y=r['splits'][i]
        assert r['results'][i]['ids']==raw[key]['results'][i]['ids']
        assert (x['at'],x['raw'],x['choice'])==(y['at'],y['choice'],y['raw'])
        near=max(x['rank'],y['rank'])<=2 and min(x['gap'],y['gap'])>=0 and max(x['gap'],y['gap'])<=.25
        print('near' if near else 'REVIEW',key,i,role,label,x['at'],y['m'],x['m'],y['rank'],x['rank'],round(y['gap'],6),round(x['gap'],6))
        if not near and role in ('noise0','noise1','trial','confirm'):eligible[label]=False
        split+=1
    if role in ('noise0','noise1','trial','confirm'):rows[label]+=1
assert len(v)==33,len(v)
for k,x in v.items():assert len(x['stock'])==25 and x['long']==x['stock']==x['slab'],k
for label in eligible:assert rows[label]==(24 if label==d['base'] else 12),rows
print('MEASURED 33 x 3 matched fixed marks, 4x160 logit rows byte equal, counts',dict(rows),'splits including comparison',split,'kernel and scheduler parity only',eligible)
hashes={str(p):digest(p) for p in evidence+[Path(__file__)]}
for label,ok in eligible.items():
    with open(w/(label+'.gate.json'),'x') as out:
        json.dump(dict(spec=label,bank=digest(bank/'SHA256SUMS'),correct=ok,compiler=True,files=hashes),out,indent=2)
