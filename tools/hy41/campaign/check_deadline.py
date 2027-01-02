#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Deterministic deadline tests based on a recorded CPU-only authored tool transcript."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import ARCHIVE, BUCKET, require, strict_json, write, selections
from capture import records
from collect import validate_row, scores
from regrade import Replay, TRANSPORT
import measurements


def simulate(reference,proof,when):
    row=deepcopy(reference)
    tap=deepcopy(proof)
    clock=tap['trial']
    boundary=clock[0]+600
    render=when=='render'
    tap['trial']=clock[:3 if render else 2]+[boundary+.001,boundary+.002]
    tap['sessions']=tap['sessions'][:1]
    tap['renderer']=tap['renderer'][:2 if render else 1]
    tap['grading']=[]
    tap['graded_s']=boundary+.003
    tap['outer_ns'][-2:]=[round(1e9*(boundary+.0025)),round(1e9*(boundary+.0035))]
    row['turns']=row['turns'][:len(tap['renderer'])]
    row['observations']=row['observations'][:1]
    obs=row['observations'][0]
    if render:
        tap['renderer'][-1]['end']=round(1e9*boundary)
        row['turns'][-1].pop('finish')
    else:
        tap['sessions'][0][-1]=round(1e9*(boundary-.0002))
        left,right=tap['sessions'][0]
        obs['session_wall_s']=(right-left)/1e9
    elapsed=tap['trial'][-1]-tap['trial'][0]
    row.update(status='timeout',deadline_class=when,passed=0,solved=False,answer_sha256=None,
               calls=int(render),final=False,generated=obs['native_tokens'],native_generated=obs['native_tokens'],
               discarded=0,reason_tokens=obs['reasoning_tokens'],request_s=elapsed,wall_s=elapsed,
               end_to_end_s=tap['graded_s']-tap['arrivals_s'],
               grade_overhead_s=tap['graded_s']-tap['ready_s']-elapsed)
    return row,tap


def controls(root):
    first=lambda name:strict_json((root/name).read_bytes().splitlines()[0])
    require(strict_json((root/'live.json').read_bytes())['status']=='FIXTURE','CPU archive required')
    row,proof=first('tasks.jsonl'),first('measurements.jsonl')
    require(row['kind']=='tool' and row['calls']==2 and row['status']=='solved','need two-tool reference')
    slot=next(rec for rec in selections('T02',3,None) if rec[0]==row['ordinal'])
    arm=strict_json((root/'task-plan.json').read_bytes())['identity']['proposal_arm']
    native=next(records((root/'server.log').read_text(),arm))
    replay=Replay(ARCHIVE/'build/engines/hy41/tokenizer.json')
    seen=[]
    def reject(k,fn):
        try:fn()
        except (RuntimeError,ValueError):
            seen.append(k)
            return
        raise AssertionError('accepted '+k)
    for when in ('trial','render'):
        failure,tap=simulate(row,proof,when)
        def verify(r,t):
            validate_row(r,slot)
            measurements.check(r,t)
            replay.check(r,slot[1],slot[2],[native],None,t['trial'])
        verify(failure,tap)
        summary=scores([failure],601,offline=True)
        require(summary['unverified_timeouts']==1 and summary['verified_timeouts']==0,
                'undispatched or trial timeout counted for quality')
        reject(when+'-credited',lambda:verify(dict(failure,solved=True),tap))
        reject(when+'-wrong-call',lambda:verify(dict(failure,calls=int(not failure['calls'])),tap))
        reject(when+'-early-error',lambda:verify(dict(failure,deadline_class='session'),tap))
        wrong=deepcopy(tap)
        wrong['trial'].pop(-2)
        reject(when+'-missing-clock',lambda:verify(failure,wrong))
    for cold in (True,False):
        early=deepcopy(row)
        early.update(cold=cold,status='timeout',passed=0,solved=False)
        early['observations'][-1]['error']='TimeoutError'
        require(measurements.deadline_class(early,proof,early['observations'])=='unverified-transport',
                'early HTTP cancellation scored as deadline')
        for error in TRANSPORT:
            late=deepcopy(early)
            crossed=deepcopy(proof)
            crossed['trial'][-1]=crossed['trial'][0]+601
            late['observations'][-1]['error']=error
            late['deadline_class']=measurements.deadline_class(late,crossed,late['observations'])
            stats=scores([late],601,offline=True)
            require(late['deadline_class']=='unverified-transport' and stats['transport_errors']==1
                    and stats['unverified_timeouts']==1 and stats['statuses']=={'timeout':1},
                    'deadline erased a transport failure')
            seen.append(('cold-' if cold else 'warm-')+'deadline-'+error)
    require(measurements.deadline_class(dict(row,status='timeout'),dict(proof,session_admission=None),[])
            =='unverified-admission','unobserved health allowed')
    return seen


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--accounting',type=Path,required=True)
    a=p.parse_args()
    require(all(path.resolve().is_relative_to((BUCKET/'tools').resolve()) for path in (a.out,a.accounting)),
            'use the private CPU tree')
    faults=controls(a.accounting/'T02')
    result=dict(scope='authored local token replay, synthetic boundary clocks',status='PASS',
                native_regrades=2,negative=faults,unverified_infrastructure=3,
                model_measurements=0,device_access=False,promotion=False)
    write(a.out,result)
    print(json.dumps(result))
