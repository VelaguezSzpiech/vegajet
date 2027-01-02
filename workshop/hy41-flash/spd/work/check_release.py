#!/usr/bin/env python3
"""Bind the already authorized certification to the tested artifacts. Never grants card admission."""
import json,sys,re
from pathlib import Path
w=Path(__file__).resolve().parent;sys.path[:0]=[str(w.parent/'src/tests/hy41_sprint'),str(w)]
from sprint import require,sha,SPRINT
from compare import compare
from deep import outputs
import certify

def test(name):
    p=w/'cards'/(name+'.log')
    require('1 passed' in (w/(name+'.runner')).read_text(), 'missing pytest pass '+name)
    t=p.read_text();require('SPRINT PASS '+sha(w/(name+'.json')) in t,'manifest/log mismatch '+name)
    require('STOPPED' not in t and 'FAIL ' not in t, 'failed run '+name)
    if 'deep' not in name:
        require('6 of 6 facts' in t,'facts missing');compare(w/'cards/A-needle8-01.log',p,3)
    return t

def check_pair(letter,raw,m4):
    values=[]
    for suffix in ('A1','B1','A2'):
        t=test(letter+'-'+suffix)
        values.append([int(re.search(r'^MEASURED VERIFY .* rows 1: 399 passes, .*?median (\d+)',t,re.M)[1]),
                       int(re.search(r'^MEASURED VERIFY .* rows 4: .*?median (\d+)',t,re.M)[1])])
    savings=[(a+c)/2-b for a,b,c in zip(*values)];print(letter,values,savings)
    require(savings[0]>=raw and savings[1]>=m4 and all(b<min(a,c) for a,b,c in zip(*values)),'paired gain below gate')
    return savings

def check(model):
    require(model in ('M2','M3'),'unknown model')
    meta=json.loads((w/(model+'-exact.json')).read_text());tag=meta['commit'][:8]
    certify.tag=tag;cert=json.loads((w/f'cert-stage-{tag}.json').read_text());stage=Path(cert['live']);certify.verify(stage,cert)
    require(cert['original_manifest']==sha(w/(model+'-exact.json')),'unmatched manifest')
    for p in Path(meta['live']).rglob('*'):
        if p.is_file() and p.name not in ('serve.sh','live.sha256'):
            require(sha(p)==sha(stage/p.relative_to(meta['live'])),'staging mismatch: '+p.name)
    test(model+'-exact');test('A-deep');test(model+'-deep')
    require(outputs(w/'cards/A-deep.log')==outputs(w/'cards'/(model+'-deep.log')),'suffix mismatch')
    require('M2 actual objects Q5 extra instrumented audit PASS' in (SPRINT/'LEDGER.tsv').read_text(),'A audit missing')
    gains={'I':check_pair('I',0,0)}
    if model=='M3':gains['T']=check_pair('T',252,756)
    require('0 refused: PASS' in (w/f'merge{model[1]}.log').read_text(),'module gate')
    require((w/(model+'-deep-sim.rc')).read_text().strip()=='0','no deep simulator pass')
    out=dict(sha256=cert['sha256'],tested=meta,paired_savings_us=gains,synthetic_suffixes=5)
    path=w/f'approved-{tag}.json'
    if path.exists():require(out==json.loads(path.read_text()),'different prior status')
    else:path.open('x').write(json.dumps(out,indent=2)+'\n')
    print('PASS certification prerequisites:',tag)

if __name__=='__main__':check(sys.argv[1])
