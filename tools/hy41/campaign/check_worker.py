#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Separate an executable grader timeout from a scored wrong answer using CPU controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
import offline
import collect
import natural
from common import BUCKET, PILOT, canonical, observed_grade, require, strict_json, write
from measurements import check
from regrade import Replay
from scoring import pilot_eligible


def verify(out):
    failures=[]
    def expire(cmd,**options):
        require(cmd[1]=='-ISB' and Path(cmd[-1]).name=='sql_worker.py' and options['timeout']==4 and
                options['env']=={} and options['capture_output'] is True,'unexpected process invocation')
        failures.append(1)
        raise subprocess.TimeoutExpired(cmd,options['timeout'])
    a=offline.options(out,PILOT,count=1)
    with patch.object(subprocess,'run',expire):
        rows,identity,slots=offline.execute(a)
    row,=rows
    proof=strict_json((out/'measurements.jsonl').read_bytes())
    summary=collect.scores(rows,1,True)
    require(row['kind']=='fix' and row['final'] and not row['solved'] and row['passed']==0 and
            row['status']=='wrong' and proof['worker_timeout'] is row['worker_timeout'] is True and
            summary['worker_timeouts']==1 and summary['transport_errors']==0 and len(failures)==2,
            'lost original score, worker timeout, or regrade')
    _,case,_=slots[row['ordinal']]
    clean,timeout=observed_grade(case,canonical(case.reference).decode(),out)
    require(not timeout and clean[0]==clean[1]==row['total'],'known-good SQL did not execute')
    ordinary,timeout=observed_grade(case,'{}',out)
    require(not timeout and ordinary==(0,row['total']),'ordinary wrong answer marked as timeout')
    for field in ('worker_timeout',):
        offline.rejected(lambda:check({**row,field:False},proof))
        offline.rejected(lambda:check(row,{**proof,field:False}))
    try:
        collect.prior(out,identity,slots,offline=True,replay=Replay(offline.BUILD/'tokenizer.json'))
    except RuntimeError as err:
        require('different executable grader timeout' in str(err),'wrong recovery gate')
    else:
        raise AssertionError('successful worker replay rewrote a timeout')
    for split in ('pilot','confirmation'):
        report=dict(split=split,comparison='T01-direct',count=120,regraded=120,missing=[],ordered_inputs=True,
                    statuses={'wrong':1},drift=[],input_collections=[dict(status='COLLECTED')],
                    worker_timeouts=summary['worker_timeouts'],
                    natural=dict(complete=True,matched_cold=True,registered=dict(primary='all'),
                                 solve=dict(all=dict(delta=.5,ci95=[.2,.9]))))
        natural.verdict(report)
        require(not report['eligible_for_confirmation'] and not report['quality_gain'] and
                not report['promotion'],'worker fault incorrectly yielded solve gain')
        valid=deepcopy(report)
        valid['worker_timeouts']=0
        natural.verdict(valid)
        require(valid['eligible_for_confirmation'] is (split=='pilot') and
                valid['quality_gain'] is (split=='confirmation'),'control score not eligible')
    timed=dict(split='pilot',comparison='T04',blocks=5,cold=False,missing=[],drift=[],count=900,
               regraded=900,parity_checks=840,statuses={'wrong':1},ordered_inputs=True,intact_brackets=True,
               input_collections=[dict(status='COLLECTED')],paired_end_to_end={},
               paired=dict(prompt_parity=True,tokenizer_speedup=dict(ci95=[1.5,2],median=1.6)))
    require(pilot_eligible(timed) and not pilot_eligible(dict(timed,worker_timeouts=1)),
            'timed finalist after worker fault')
    return dict(status='PASS',scope='CPU scripted known-correct query and forced worker expiry',
                injected_timeouts=len(failures),natural_rejected=2,timed_rejected=1,
                changed_replay_rejected=True,ordinary_wrong_timeout=False,positive_checks=clean[0],
                device_access=False,model_measurements=0,promotion=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and not a.out.exists(),
            'new CPU control path required')
    fields=verify(a.out)
    write(a.out/'summary.json',fields)
    print(json.dumps(fields))
