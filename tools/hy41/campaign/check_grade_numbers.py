#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Separate numeric sentinel controls for the frozen task and tool grader."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import ARCHIVE, BUCKET, frozen, paired, require, verify_freeze, write
from measurements import Clock


def exercise(raw,expected,tool,version):
    data='{"reply":{"line":'+raw+'}}'
    target={'reply':{'line':expected}}
    step=('lookup',target,dict(done=True))
    reference=dict(done=True) if tool else target
    case=SimpleNamespace(prompt='controlled numeric trial',kind='tool' if tool else 'document',
                         steps=[step] if tool else [],tests=[],tools=[],reference=reference)
    replies=[]
    if tool:
        replies.append(dict(finish='tool_calls',content='',calls=[dict(name='lookup',arguments=data)],
                            reasoning_content='',tokens=7,reason_tokens=0))
    replies.append(dict(finish='stop',content='{"done":true}' if tool else data,calls=[],
                        reasoning_content='',tokens=3,reason_tokens=0))
    session=SimpleNamespace(complete=lambda *args:replies.pop(0))
    client=SimpleNamespace(begin=lambda **kw:session)
    renderer=SimpleNamespace(render=lambda *args:('opaque',[1,2],{}))
    slot=dict(cold=False,arm='high')
    trial=Clock(version.trial)
    result=trial.run(case,slot,client,renderer,None)
    require(len(trial.take())>=3 and not result['retries'],'did not enter the standard trial')
    return result


def test():
    verify_freeze(ARCHIVE/'build/engines/hy41/tokenizer.json')
    require(frozen.trial.__code__ is paired.trial.__code__ and frozen.grade.__code__ is paired.grade.__code__
            and paired.trial.__globals__['check_call'] is paired.check_call,'grader code drift')
    # Only scripted decimals chosen to alias another binary64 value are used.
    fits=[('2.0',2.),('2',2),('200e-2',2.),('9007199254740993',9007199254740993),('0.1',0.1)]
    losses=[('2.0000000000000001',2.),('1e-400',0.),('-1e-400',-0.),('4e-324',5e-324),
            ('20000000000000001e-16',2.),('19999999999999999e-16',2.),
            ('9007199254740993.0',9007199254740992.)]
    for tool in (True,False):
        for raw,expected in fits:
            result=exercise(raw,expected,tool,paired)
            require(result['solved'] and result['calls']==int(tool),'lossless number rejected')
        for raw,expected in losses:
            prior=exercise(raw,expected,tool,frozen)
            require(prior['solved'],'control did not reproduce the original rounding alias')
            result=exercise(raw,expected,tool,paired)
            require(not result['solved'] and not result['passed'] and not result['calls'] and
                    result['status']==('invalid' if tool else 'wrong'),'rounded grade or tool credited')
    return dict(status='PASS',scope='numeric grading controls on scripted sentinels only',
                genuine_controls=2*len(fits),legacy_aliases=2*len(losses),rejected=2*len(losses),
                model_measurements=0,live=False,hardware=False,timing_promotion=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    target=p.parse_args().out
    require(target.resolve().is_relative_to((BUCKET/'tools').resolve()) and not target.exists(),
            'new CPU evidence required')
    result=test()
    write(target,result)
    print(json.dumps(result))
