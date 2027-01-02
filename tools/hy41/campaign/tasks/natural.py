# SPDX-License-Identifier: AGPL-3.0-only
"""Separate, paired 1:1 natural completion assessment. Never a timing gate."""
from collections import Counter
import math
import random

import paired
from compare import require
from grade import canonical
from suite import suite

SEED=1229
SAMPLES=10000


def roster(experiment,split):
    """Preserve the same task order within a pair. Reverse the group order for confirmation."""
    require(split in ('pilot','confirmation') and experiment in paired.PAIRS,'unregistered quality arms')
    cases=list(suite(split))
    require(len({case.id for case in cases})==len(cases)==60 and
            Counter(c.kind for c in cases)=={k:12 for k in ('fix','feature','tool','reason','document')},
            'different natural task cohort')
    random.Random(f'{SEED}:natural:{split}').shuffle(cases)
    arms=paired.PAIRS[experiment]
    for group,arm in enumerate(arms if split=='pilot' else reversed(arms)):
        for i,case in enumerate(cases):
            yield group*60+i,case,dict(natural=True,group=group,split=split,comparison=experiment,
                    block=0,leg=arms.index(arm),arm=arm,id=case.id,cold=i==0)


def registration(experiment):
    groups={split:[row for _,_,row in roster(experiment,split)] for split in ('pilot','confirmation')}
    require(not {r['id'] for r in groups['pilot']}.intersection(r['id'] for r in groups['confirmation']),
            'overlapping natural evaluation splits')
    return dict(schema=1,arms=list(paired.PAIRS[experiment]),seed=SEED,greedy=True,draws=SAMPLES,
                unit='whole task ID',primary='tool' if experiment=='T02' else 'all',
                solve='all required checks and a valid final response',timing_promotion=False,
                allocation='one observation per arm per task, first on each launch cold',
                assignment_sha256=paired.digest(canonical(groups)))


def physical(record,first):
    i,case,slot=record
    return i,case,dict(slot,cold=first)


def select(a,slots,completed):
    """Only the next fixed ordinal may run. A restarted process always starts cold."""
    n=len(completed)
    require(a.start==0 and not a.task_id and not a.cold and a.count>0 and
            list(completed)==list(range(n)) and n<120,'skipped, repeated or exhausted natural schedule')
    first=slots[n][2]
    require((first['arm']=='overlay') is a.overlay,'next natural arm requires '+first['arm'])
    end=min(n+a.count,(first['group']+1)*60)
    # A matched second arm stops at every observed first-arm process boundary.
    if n>=60:
        require(completed[n-60]['first_in_process'] is True,
                'second-arm startup mismatch, assessment is inconclusive')
        boundary=min([120]+[i+60 for i in range(n-59,60) if completed[i]['first_in_process']])
        require(end>=boundary,'second-arm selection would add an unmatched cold boundary')
        end=boundary
    return [physical(slots[i],i==n) for i in range(n,end)]


def chronology(inputs,rows,slots):
    """Require one contiguous arm per launch and one real cold boundary per launch."""
    cursor=0
    for lease in inputs:
        ids=lease['ordinals']
        end=cursor+len(ids)
        require(ids and all(type(i) is int for i in ids) and ids==list(range(cursor,end)) and end<=len(rows) and
                cursor//60==(end-1)//60,'mixed, skipped or overlapping natural group')
        for i in ids:
            row=rows[i]
            _,case,slot=physical(slots[i],i==cursor)
            require(type(row['ordinal']) is int and row['ordinal']==i and
                    row['first_in_process'] is (i==cursor) and row['kind']==case.kind and
                    canonical({k:row[k] for k in slot})==canonical(slot),
                    'wrong task, arm or startup in natural schedule')
        secs=lease['seconds']
        require(type(secs) in (float,int) and math.isfinite(secs) and secs>0 and
                sum(rows[i]['end_to_end_s'] for i in ids)<=secs,'unbilled natural task time')
        cursor=end
    require(cursor==len(rows),'unclaimed natural observations')


def bootstrap(pairs,expected):
    """Resample complete paired outcomes. Failed attempts retain their zero."""
    require(len(pairs)==expected and all(type(a) is type(b) is bool for a,b in pairs),
            'unpaired, incomplete or invalid solve observations')
    rng=random.Random(SEED)
    values=[int(b)-int(a) for a,b in pairs]
    draws=sorted(sum(rng.choices(values,k=expected))/expected for _ in range(SAMPLES))
    control,candidate=map(sum,zip(*pairs))
    return dict(tasks=expected,control_solved=control,candidate_solved=candidate,
                control_rate=control/expected,candidate_rate=candidate/expected,
                delta=(candidate-control)/expected,ci95=[draws[249],draws[9749]],
                control_only=values.count(-1),candidate_only=values.count(1),draws=SAMPLES,seed=SEED)


def summarize(rows,inputs,identity):
    """Called after native reconstruction, independent regrading and supervised lease verification."""
    experiment=identity['experiment']
    expected=registration(experiment)
    require(canonical(identity['natural'])==canonical(expected) and type(identity['blocks']) is int
            and identity['blocks']==1 and identity['cold'] is False,
            'changed natural assessment protocol')
    slots={i:(i,c,s) for i,c,s in roster(experiment,identity['split'])}
    chronology(inputs,rows,slots)
    a,b=paired.PAIRS[experiment]
    results={}
    for arm in (a,b):
        subjects=[r for r in rows if r['arm']==arm]
        if not subjects:
            continue
        jobs=[j for j in inputs if rows[j['ordinals'][0]]['arm']==arm]
        billed=sum(j['seconds'] for j in jobs)
        solved=sum(row['solved'] for row in subjects)
        coding=sum(row['solved'] and row['kind'] in ('fix','feature') for row in subjects)
        results[arm]=dict(attempts=len(subjects),solved=solved,coding_solved=coding,
                supervised_wall_s=billed,solved_per_wall_hour=3600*solved/billed,
                coding_solved_per_mixed_wall_hour=3600*coding/billed,launches=len(jobs),
                statuses=dict(Counter(r['status'] for r in subjects)),
                cold_ids=[r['id'] for r in subjects if r['first_in_process']],
                partial_checks=sum(r['passed'] for r in subjects if not r['solved']),
                calls=sum(r['calls'] for r in subjects),retries=sum(r['retries'] for r in subjects),
                discarded_tokens=sum(r['discarded'] for r in subjects),
                generations=sum(len(r['observations']) for r in subjects))
    out=dict(registered=expected,by_arm=results,complete=len(rows)==120,
             timing_promotion=False,wall_scope='sum of supervised lease walls including queue and drain')
    if not out['complete']:
        return out
    index={(r['id'],r['arm']):r for r in rows}
    require(len(index)==120,'duplicate natural task observation')
    task_ids=sorted({r['id'] for r in rows})
    require(len(task_ids)==60,'wrong natural task identity set')
    out['paired_ids']=[dict(id=t,kind=index[t,a]['kind'],control=index[t,a]['status'],
                            candidate=index[t,b]['status']) for t in task_ids]
    out['matched_cold']=results[a]['cold_ids']==results[b]['cold_ids']
    out['solve']={}
    for key,kinds,count in (('all',None,60),('coding',('fix','feature'),24),('tool',('tool',),12)):
        pairs=[(index[t,a]['solved'],index[t,b]['solved']) for t in task_ids
               if kinds is None or index[t,a]['kind'] in kinds]
        out['solve'][key]=bootstrap(pairs,count)
    return out


def verdict(report):
    """A positive pilot screens an arm only. Confirmation can establish quality, never speed."""
    report.update(quality_gain=False,timing_promotion=False,promotion=False,eligible_for_confirmation=False)
    outcome=report['natural']
    if (not outcome['complete'] or not outcome['matched_cold'] or report['count']!=120 or
            report['regraded']!=120 or report['missing'] or report['drift'] or
            not report['ordered_inputs'] or report['statuses'].get('transport') or report.get('unverified_timeouts') or
            report.get('verified_timeouts',0)!=report['statuses'].get('timeout',0) or
            report.get('transport_errors') or report.get('worker_timeouts') or
            any(r['status'] not in ('COLLECTED','OBSERVATION_ONLY') for r in report['input_collections'])):
        return
    estimate=outcome['solve'][outcome['registered']['primary']]
    exact=report['comparison']=='T04'
    if report['split']=='pilot':
        report['eligible_for_confirmation']=(report['parity_checks']>=60 and
               estimate['control_only']==estimate['candidate_only']==0 if exact else estimate['delta']>0)
    elif report['split']=='confirmation' and not exact:
        report['quality_gain']=estimate['ci95'][0]>0
