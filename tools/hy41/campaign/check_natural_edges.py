#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge quality-only statistics and eligibility in memory, without scoring a real model."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import BUCKET, canonical, digest, paired, require, strict_json, write
import collect
import natural


def challenge(source):
    rejected=[]
    def reject(tag,fn):
        try:
            fn()
        except ValueError:
            require(tag not in rejected,'duplicate control')
            rejected.append(tag)
            return
        raise AssertionError('accepted '+tag)
    rows=[]
    leases=[]
    identity=None
    for i in range(4):
        path=source/('group-'+str(i))
        plan=strict_json((path/'task-plan.json').read_bytes())
        require(plan['offline'] is True,'expected a scripted control')
        identity=identity or plan['identity']
        require(plan['identity']==identity,'inconsistent scripted groups')
        group=[strict_json(raw) for raw in (path/'tasks.jsonl').read_bytes().splitlines()]
        rows.extend(group)
        leases.append(dict(ordinals=[row['ordinal'] for row in group],job='synthetic-'+str(i),
                           seconds=1+sum(r['end_to_end_s'] for r in group),status='COLLECTED',
                           created=100+i*2,drained=101+i*2,started_epoch_ns=10000+i*500,final_epoch_ns=10100+i*500))
    require(identity['experiment']=='T01-direct' and len(rows)==120 and all(r['solved'] is True for r in rows),
            'wrong private comparison fixture')
    slots={i:(i,c,s) for i,c,s in natural.roster('T01-direct','pilot')}
    args=SimpleNamespace(start=0,count=60,task_id=None,overlay=False,cold=False,split='confirmation',
                         experiment='T01-direct',blocks=1,pilot_runs=['synthetic-pilot'])
    def schedule(n,**kw):
        cfg=SimpleNamespace(**{**vars(args),**kw})
        return natural.select(cfg,slots,dict(enumerate(rows[:n])))
    for n,size in ((0,60),(25,35),(60,25),(85,35)):
        selected=schedule(n)
        require(len(selected)==size and [s['cold'] for _,_,s in selected]==[True]+[False]*(size-1),
                'mismatched second-arm boundary')
    reject('short-second-arm',lambda:schedule(60,count=10))
    reject('extra-restart-after-early-timeout',lambda:schedule(70))
    reject('manual-skip',lambda:schedule(0,start=1))
    reject('pick-task',lambda:schedule(0,task_id='x'))
    reject('foreign-weight-arm',lambda:schedule(60,overlay=True))
    reject('timed-cold-crossfeed',lambda:schedule(60,cold=True))
    reject('exhausted',lambda:schedule(120))
    reject('missing-ordinal',lambda:natural.select(args,slots,{1:rows[1]}))
    reject('reordered-leases',lambda:natural.chronology(leases[::-1],rows,slots))
    reject('truncated-prefix',lambda:natural.chronology(leases[:-1],rows,slots))
    reject('joint-arms',lambda:natural.chronology([dict(ordinals=list(range(120)),seconds=1e6)],rows,slots))
    reject('cost-dropped',lambda:natural.chronology([dict(leases[0],seconds=0.00001),*leases[1:]],rows,slots))
    reject('changed-first',lambda:natural.chronology(leases,[dict(rows[0],first_in_process=False),*rows[1:]],slots))
    reject('changed-task',lambda:natural.chronology(leases,[dict(rows[0],id=rows[1]['id']),*rows[1:]],slots))
    reject('cross-arm',lambda:natural.chronology(leases,[dict(rows[0],arm=rows[-1]['arm']),*rows[1:]],slots))
    reject('unsafe-score-type',lambda:natural.bootstrap([(0,True)]*60,60))
    reject('incomplete-score',lambda:natural.bootstrap([(True,False)]*59,60))
    summary=natural.summarize(rows,leases,identity)
    require(summary['complete'] and summary['matched_cold'] and not summary['timing_promotion']
            and [summary['solve'][key]['tasks'] for key in ('all','coding','tool')]==[60,24,12]
            and all(s['delta']==0 and s['ci95']==[0,0] and s['draws']==10000
                    for s in summary['solve'].values()),'scripted identity/replay gate')
    base=dict(comparison='T01-direct',split='pilot',count=120,regraded=120,missing=[],ordered_inputs=True,
              statuses={},drift=[],natural=summary,input_collections=leases,parity_checks=60)
    # Counterfactuals exist only inside this process. Do not write predictions or live-style receipts.
    plus=natural.bootstrap([(False,True)]*24+[(True,True)]*36,60)
    weak=natural.bootstrap([(False,True)]+[(True,True)]*59,60)
    minus=natural.bootstrap([(True,False)]*24+[(True,True)]*36,60)
    require(plus['ci95'][0]>0 and weak['delta']>0 and weak['ci95'][0]==0 and minus['ci95'][1]<0
            and canonical(plus)==canonical(natural.bootstrap([(False,True)]*24+[(True,True)]*36,60)),
            'nonreproducible whole-ID bootstrap')
    def vote(estimate=None,**kw):
        r=deepcopy(dict(base,**kw))
        if estimate is not None:
            r['natural']['solve']['all']=estimate
        natural.verdict(r)
        require(not r['timing_promotion'] and not r['promotion'],'timing or deployment credit')
        return r
    require(not vote()['eligible_for_confirmation'] and vote(weak)['eligible_for_confirmation'] and
            not vote(plus)['quality_gain'] and vote(plus,split='confirmation')['quality_gain'] and
            not vote(weak,split='confirmation')['quality_gain'] and
            not vote(minus,split='confirmation')['quality_gain'],'incorrect solve-only gate')
    require(vote(comparison='T04')['eligible_for_confirmation'] and
            not vote(comparison='T04',parity_checks=59)['eligible_for_confirmation'] and
            not vote(plus,comparison='T04')['eligible_for_confirmation'] and
            not vote(plus,comparison='T04',split='confirmation')['quality_gain'],'T04 parity gate')
    blocked=0
    for kw in (dict(count=119),dict(regraded=119),dict(missing=[4]),dict(drift=['x']),
               dict(ordered_inputs=False),dict(statuses={'transport':1}),dict(unverified_timeouts=1),
               dict(statuses={'timeout':1},transport_errors=1),
               dict(input_collections=[dict(status='HOLD_STATE')]),dict(natural=dict(summary,complete=False)),
               dict(natural=dict(summary,matched_cold=False))):
        for split in ('pilot','confirmation'):
            r=vote(plus,split=split,**kw)
            require(not r['eligible_for_confirmation'] and not r['quality_gain'],'unsafe quality promotion')
            blocked+=1
    # Authorization must consume a complete pilot and bind every supervised job and clock.
    control=dict(identity,split='confirmation')
    with patch.object(collect,'result',return_value=vote()):
        reject('ineligible-pilot',lambda:collect.authorize(args,control))
    with patch.object(collect,'result',return_value=vote(plus)):
        approved=collect.authorize(args,control)
        require(approved['pilot_result']==digest(vote(plus)) and len(approved['pilot_jobs'])==4,
                'wrong pilot authorization')
    fresh=dict(job='fresh',created=108,drained=109,started_epoch_ns=12000,final_epoch_ns=12100)
    collect.distinct_leases(approved,[fresh])
    for key,value in (('created',106),('started_epoch_ns',11600),('job',leases[-1]['job'])):
        reject('confirmation-'+key,lambda:collect.distinct_leases(approved,[dict(fresh,**{key:value})]))
    reject('duplicate-confirmation',lambda:collect.distinct_leases(approved,[fresh,fresh]))
    reject('divergent-parent',lambda:collect.parents(source/'group-0',[fresh]))
    return dict(status='PASS',scope='counterfactual gate logic on scripted CPU controls only',
                scripted_tasks=len(rows),withheld_requests=0,model_measurements=0,hardware=False,
                timing_promotion=False,blocked_verdicts=blocked,rejected=rejected)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--fixture',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    require(all(path.resolve().is_relative_to((BUCKET/'tools').resolve()) for path in (a.out,a.fixture))
            and not a.out.exists(),'private evidence required')
    result=challenge(a.fixture)
    write(a.out,result)
    print(json.dumps(result))
