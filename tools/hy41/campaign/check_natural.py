#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Test 1:1 natural completion collection with authored replies. No held-out inference."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import BUCKET, canonical, digest, paired, require, write
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from offline import execute, options
import collect
import natural


def denied(label,fn,seen):
    try:
        fn()
    except (ValueError,RuntimeError):
        require(label not in seen,'duplicate negative')
        seen.append(label)
        return
    raise AssertionError('accepted '+label)


def layouts():
    cases={}
    for exp in paired.PAIRS:
        policy=natural.registration(exp)
        require(policy['timing_promotion'] is False,'timing escape')
        for split in ('pilot','confirmation'):
            slots={i:(i,c,s) for i,c,s in natural.roster(exp,split)}
            done={}
            while len(done)<120:
                start=len(done)
                cold=start%60 in (0,25)
                require(cold,'unexpected resume position')
                a=options(None,exp,25 if start==0 else 60,quality_only=True,blocks=1,split=split,
                          overlay=slots[start][2]['arm']=='overlay')
                rows=collect.remaining(a,slots,done)
                require(len(rows)==(25 if start%60==0 else 35) and
                        [s['cold'] for i,c,s in rows]==[True]+[False]*(len(rows)-1),'unmatched startup')
                done.update({i:dict(s,first_in_process=s['cold']) for i,c,s in rows})
            require([v['id'] for v in done.values()][:60]==[v['id'] for v in done.values()][60:],
                    'arms have different task order')
        cases[exp]=policy['assignment_sha256']
    return cases


def controls(root,exp,prior_count):
    inputs=[]
    folders=[]
    legs=[]
    failed=[]
    context=dict(quality_only=True,blocks=1)
    while len(legs)<120:
        arm=list(paired.PAIRS[exp])[len(legs)//60]
        a=options(root/('group-'+str(len(inputs))),exp,prior_count if not inputs else 60,
                  resume=list(folders),overlay=arm=='overlay',**context)
        observed,identity,slots=execute(a)
        require(observed and observed[0]['cold'] and all(not row['cold'] for row in observed[1:]),
                'missing cold start or warm continuation')
        folders.append(a.out)
        inputs.append(dict(ordinals=[row['ordinal'] for row in observed],status='FIXTURE',
                           seconds=sum(row['end_to_end_s'] for row in observed)+1.))
        legs.extend(observed)
    require(len(legs)==120 and all(row['solved'] for row in legs) and
            sum(row['calls'] for row in legs)==48 and sum(row['passed'] for row in legs)==816,
            'missing controlled pilot outcomes')
    a=options(root/'unused',exp,60,resume=folders,**context)
    _,done,_=collect.gather(a,identity,offline=True,regrade=True)
    require(canonical(legs)==canonical(list(done.values())),'different native regrade')
    result=natural.summarize(legs,inputs,identity)
    require(result['complete'] and result['matched_cold'] and result['timing_promotion'] is False
            and result['solve']['all']['ci95']==[0.,0.] and result['solve']['all']['tasks']==60,
            'bad controlled 1:1 pairing')
    for fault in ('cohort','arm','startup','ordinal','group','wrong-id','wrong-leg'):
        bad=deepcopy(legs)
        entry=bad[0]
        if fault=='cohort':entry['split']='confirmation'
        if fault=='arm':entry['arm']=legs[60]['arm']
        if fault=='startup':entry['cold']=entry['first_in_process']=False
        if fault=='ordinal':entry['ordinal']=1
        if fault=='group':entry['group']=1
        if fault=='wrong-id':entry['id']=legs[1]['id']
        if fault=='wrong-leg':entry['leg']=1
        denied(fault,lambda:natural.chronology(inputs,bad,slots),failed)
    for fault in ('unbilled','mixed','skip','duplicate','reverse'):
        bad=deepcopy(inputs)
        if fault=='unbilled':bad[0]['seconds']=.001
        if fault=='mixed':bad[0]['ordinals']=list(range(61))
        if fault=='skip':bad.pop(0)
        if fault=='duplicate':bad.append(bad[-1])
        if fault=='reverse':bad.reverse()
        denied(fault,lambda:natural.chronology(bad,legs,slots),failed)
    denied('assignment',lambda:natural.summarize(legs,inputs,dict(identity,
           natural=dict(identity['natural'],seed=0))),failed)
    denied('post-hoc-start',lambda:natural.select(options(None,exp,start=3),slots,{}),failed)
    denied('nonprefix',lambda:natural.select(options(None,exp),slots,{1:legs[0]}),failed)
    denied('legacy-gather',lambda:collect.gather(options(None,exp),identity,offline=True),failed)
    denied('fixture-to-live',lambda:collect.gather(a,identity),failed)
    complete=dict(natural=result,count=120,comparison=exp,split='pilot',regraded=120,
                  ordered_inputs=True,missing=[],statuses=dict(solved=120),drift=[],parity_checks=120,
                  input_collections=inputs)
    natural.verdict(complete)
    require(not complete['eligible_for_confirmation'] and not complete['promotion'] and
            not complete['quality_gain'] and not complete['timing_promotion'],'synthetic evidence accepted')
    positive=natural.bootstrap([(False,True)]*60,60)
    mixed=natural.bootstrap([(True,False)]*30+[(False,True)]*30,60)
    require(positive['ci95']==[1.,1.] and mixed['ci95'][0]<0<mixed['ci95'][1],'incorrect paired sign')
    return dict(observed=len(legs),tasks=60,turns=sum(len(row['observations']) for row in legs),
                authored_grade_checks=sum(row['passed'] for row in legs),native_regrades=len(done),
                actions=sum(row['calls'] for row in legs),cold=sum(row['cold'] for row in legs),
                warm=sum(not row['cold'] for row in legs),groups=[len(t['ordinals']) for t in inputs],
                primary=result['registered']['primary'],negative=failed,header=digest(identity))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--experiment',choices=tuple(paired.PAIRS),default='T01-direct')
    p.add_argument('--first',type=int,choices=(25,60),default=25)
    args=p.parse_args()
    require(args.out.resolve().is_relative_to((BUCKET/'tools').resolve()),'new CPU output required')
    args.out.mkdir(mode=0o700)
    summary=dict(scope='authored pilot replies and CPU controls only',status='PASS',
                 device_access=False,model_measurements=0,confirmation_requests=0,promotion=False,
                 layouts=layouts(),controls=controls(args.out,args.experiment,args.first))
    write(args.out/'proof.json',summary)
    print(json.dumps(summary))
