#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Authenticate interrupted task receipts after a real request and late response mismatch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from check_collision import crossing
import offline
from common import BUCKET,localhost,strict_json,digest,require,sha,write
from inventory import load
from capture import records
from collect import complete_admission


def validate(folder,step,index):
    plan=strict_json((folder/'task-plan.json').read_bytes())
    require(plan['offline'] and plan['selected'][-1]==index,'unexpected selected ordinal')
    terminal=folder/f'terminal-{index}.json'
    evidence=load(terminal)
    verified=load(folder/f'terminal-{index}-native.json')
    summary,obs,proof=evidence['summary'],evidence['observations'],evidence['proof']
    require(summary['ordinal']==verified['ordinal']==proof['ordinal']==index and
            summary['credit']==0 and not summary['grade_credit'] and not summary['quality_eligible']
            and not verified['quality_eligible'] and summary['error']=='RuntimeError' and
            summary['failure_phase']=='response-binding' and summary['fixture'] and
            summary['attempted']==step+1 and summary['completed_calls']==step and
            verified['terminal_sha256']==sha(terminal) and
            evidence['earlier_rows_sha256']==sha(folder/'tasks.jsonl'),'missing terminal record')
    deadline=(proof['start_s'] if summary['cold'] else proof['trial'][0])+600
    require(len(obs)==len(proof['sessions'])==len(proof['renderer'])==step+1 and
            proof['session_admission'] and proof['interrupted_s']>deadline and
            all(o['received'] and o['tool_count']==1 and not o['error'] and o['finish']=='tool_calls'
                and len(o['calls_sha256'])==64 for o in obs[:step]) and
            not obs[-1]['received'] and obs[-1]['failure_phase']=='response-binding' and
            obs[-1]['error']=='RuntimeError' and len(obs[-1]['response_sha256'])==64 and
            obs[-1]['response_prompt']==obs[-1]['expected_prompt']+1,
            'lost prior authentic calls, clock or response collision')
    native=verified['native']
    require(native['complete'] and native['requests']==step+1 and
            native['trace_offset']==evidence['trace_offset'],'incomplete synthetic native trace')
    data=(folder/'server.log').read_bytes()[native['trace_offset']:]
    require(native['slice_sha256']==sha256(data).hexdigest(),'native slice digest changed')
    actual=list(records(data.decode(),plan['identity']['proposal_arm']))
    for i,(r,item,trace) in enumerate(zip(obs,native['commitments'],actual,strict=True)):
        ids=[t['id'] for t in trace['rows']]
        require(ids and ids.pop()==item['eos'] and trace['end']['reason']=='stop' and
                trace['case']==item['case'] and trace['event_sha256']==item['event_sha256'] and
                item['rank_sha256']==digest(trace['rows']) and
                item['matched_request'] and trace['begin']['input']==r['input'] and
                item['native_ids_sha256']==digest(ids) and
                item['wire_ids_match'] is (True if i<step else None) and
                (i==step or r['output_ids_sha256']==digest(ids)),'contradictory failed ordinal proof')
    for blocked in ('PRIVATE-FIXTURE','src/main.py','src/δ.py','tool_calls:opensource'):
        require(blocked not in terminal.read_text(),'terminal free text leak')
    offline.rejected(lambda:complete_admission(folder,{}))
    return dict(ordinal=index,authenticated_tool_turns=step,authenticated_response_ids=step,
                actual_native=len(actual),failure_phase=summary['failure_phase'],
                eligibility=False,grade_credit=False)


def challenge(folder,step,cold):
    settings=offline.options(folder,'T02',count=1,cold=cold,task_id='pilot-tool-00')
    try:
        with crossing('binding',enabled=lambda:localhost.exchange.step==step):
            offline.execute(settings)
    except RuntimeError as exc:
        require(str(exc)=='invalid held-out transport envelope','wrong exception')
    else:
        raise AssertionError('binding error did not stop collection')
    plan=strict_json((folder/'task-plan.json').read_bytes())
    require(not (folder/'tasks.jsonl').read_text() and not (folder/'live.json').exists(),
            'aborted first task obtained credit')
    return validate(folder,step,plan['selected'][0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--step',type=int,choices=(0,1,2),required=True)
    p.add_argument('--cold',action='store_true')
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and not a.out.exists(),
            'new CPU control path required')
    details=challenge(a.out,a.step,a.cold)
    result=dict(status='PASS',scope='CPU scripted request binding after successful HTTP cleanup',
                cold=a.cold,device_access=False,model_measurements=0,**details)
    write(a.out/'summary.json',result)
    print(json.dumps(result))
