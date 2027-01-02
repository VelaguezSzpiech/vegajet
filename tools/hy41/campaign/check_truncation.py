#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge native bounds on a copy of an already interrupted synthetic task."""
from pathlib import Path
import argparse
from types import SimpleNamespace
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import BUCKET,canonical,require,sha,strict_json,write
from interrupted import _native
from inventory import load
from check_interrupted import validate


def challenge(src,out):
    plan=strict_json((src/'task-plan.json').read_bytes())
    require(plan['offline'],'synthetic interrupted task required')
    idx=plan['selected'][-1]
    validate(src,2,idx)
    record=load(src/f'terminal-{idx}.json')
    proof=load(src/f'terminal-{idx}-native.json')
    trusted=proof['native']['commitments']
    observed=record['observations']
    stamp=sha(src/'server.log')
    log=(src/'server.log').read_bytes()[record['trace_offset']:]
    begin=[m.start() for m in re.finditer(rb'^HY41V2 BEGIN ',log,re.M)]
    end=[m.start() for m in re.finditer(rb'^HY41V2 END ',log,re.M)]
    require(len(begin)==len(end)==3 and begin[2]<end[2],'expected three complete native attempts')
    cases={'control':log,'missing-end':log[:end[-1]],'partial-end':log[:end[-1]+11],
           'missing-begin':log[:begin[-1]],'missing-final-two':log[:end[1]],
           'missing-all':log[:end[0]]}
    answers={}
    for label,content in cases.items():
        path=out/(label+'.txt')
        with path.open('xb') as f:f.write(content)
        client=SimpleNamespace(end=time.monotonic()+2,server=SimpleNamespace(poll=lambda:1),log=path,
                               a=SimpleNamespace(ctx=262144,reset=True,trace=1))
        bound=SimpleNamespace(client=client,stops={e['eos'] for e in trusted},identity=plan['identity'])
        r=_native(bound,0,observed)
        expected={'control':3,'missing-all':0,'missing-final-two':1}.get(label,2)
        require(r['complete'] is (label=='control') and r['requests']==3 and
                canonical(r['commitments'])==canonical(trusted[:expected]),
                'invented or lost native evidence '+label)
        answers[label]=expected
    require(sha(src/'server.log')==stamp,'source evidence changed')
    return dict(status='PASS',scope='CPU interrupted synthetic only',source_sha256=stamp,
                verified_commitments=answers,device_access=False,promotion=False,
                model_measurements=0,grade_credit=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    require(all(x.resolve().is_relative_to((BUCKET/'tools').resolve()) for x in (a.source,a.out))
            and a.source.is_dir() and not a.out.exists(),'private synthetic tree required')
    a.out.mkdir(mode=0o700)
    summary=challenge(a.source,a.out)
    write(a.out/'summary.json',summary)
    print(canonical(summary).decode())
