#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Separate decode, API and wall denominators on pinned and regraded pilot results.

The primary numerator counts passing coding tasks. The primary denominator
includes the entire collection, including failures, other tasks and cooling.
This never grants speed, quality or capacity credit. Use the independent
task collector to regrade the task programs before running this report.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import random
from pathlib import Path
import re
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import require,sha,drain
import paired_clock
from transcript import same

def get(p):
    return drain.strict_json(p.read_bytes())

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,
                      allow_nan=False).encode()

def ratio(n,d):
    return n/d if d else None

def exact_count(v):
    require(type(v) is int and v>=0,'bad count')
    return v

def duration(v):
    require(type(v) in (float,int) and math.isfinite(v) and v>=0,'bad duration')
    return v

def metrics(pairs):
    totals=Counter()
    ttft=[]
    for row in pairs:
        for name in ('generated','reason_tokens','calls','retries','discarded'):
            totals[name]+=exact_count(row[name])
        for name in ('end_to_end_s','request_s','cooling_s','grade_overhead_s'):
            totals[name]+=duration(row[name])
        totals['solved']+=int(row['solved'])
        totals['tools_completed']+=int(row['kind']=='tool' and row['calls']==2 and row['solved'])
        totals['tests_available']+=exact_count(row['total'])
        totals['tests_passed']+=exact_count(row['passed'])
        require(len(row['observations'])==len(row['turns'])>0 and
                type(row['final']) is bool and type(row['solved']) is bool and
                0<=row['passed']<=row['total'] and row['solved']==(
                  row['final'] and row['passed']==row['total']>0),'grade mismatch')
        visible=0
        for obs in row['observations']:
            tm=obs['timings']
            require(obs['received'] is True and type(tm) is dict and obs['error'] is None,
                    'task has a missing time or transport error, retain for separate analysis')
            n=exact_count(obs['output_tokens'])
            visible+=n
            require(same(n,obs['native_tokens']),'different native payload')
            eos=obs['eos']
            require(eos is None or type(eos) is int,'invalid EOS record')
            commits=n+int(eos is not None)
            remaining=max(0,commits-1)
            offered,taken,rounds=(exact_count(tm[k]) for k in ('drafts_offered','drafts_taken','rounds'))
            require(taken<=offered and rounds+taken==remaining,'inconsistent draft credit')
            require(same(obs['native_end'],dict(count=commits,offered=offered,taken=taken,
                         reason='stop' if eos is not None else 'length')),
                    'unaligned last native token')
            source=obs['proposals']
            for kind in ('copy','model'):
                available,used=[exact_count(source[kind+'_'+key]) for key in ('offered','taken')]
                require(used<=available,'excess '+kind+' acceptance')
                totals[kind+'_offered']+=available
                totals[kind+'_taken']+=used
            require(source['copy_offered']+source['model_offered']==offered and
                    source['copy_taken']+source['model_taken']==taken,'attribution differs')
            totals['turns']+=1
            totals['committed_ids']+=commits
            totals['after_first_commits']+=remaining
            totals['after_first_emitted']+=max(0,n-1)
            totals['eos']+=int(eos is not None)
            totals['prompt']+=exact_count(obs['prompt'])
            totals['prompt_ms']+=duration(tm['prompt_ms'])
            totals['decode_ms']+=duration(tm['decode_ms'])
            totals['service_s']+=duration(obs['session_wall_s'])
            totals['rounds']+=rounds
            totals['offered']+=offered
            totals['taken']+=taken
            totals['rejected']+=offered-taken
            ttft.append(duration(tm['first_token_ms']))
        require(visible==row['generated']==row['native_generated'] and type(row['solved']) is bool
                and row['solved']==(row['status']=='solved') and
                (not row['solved'] or row['passed']==row['total']>0),'task numerator mismatch')
        if row['kind'] in ('feature','fix'):
            totals['coding_tasks']+=1
            totals['coding_solved']+=row['solved']
    require(totals['decode_ms'] and totals['end_to_end_s'] and ttft,'empty denominator')
    sec=totals['decode_ms']/1000
    return dict(tasks=len(pairs),distinct=len({r['id'] for r in pairs}),counts=dict(totals),
                statuses=dict(Counter(r['status'] for r in pairs)),
                prefill_ids_s=ratio(1000*totals['prompt'],totals['prompt_ms']),
                native_decode_ids_s=totals['after_first_commits']/sec,
                emitted_decode_ids_s=totals['after_first_emitted']/sec,
                decode_ms_per_commit=ratio(totals['decode_ms'],totals['after_first_commits']),
                committed_per_round=ratio(totals['after_first_commits'],totals['rounds']),
                acceptance=ratio(totals['taken'],totals['offered']),
                request_emitted_ids_s=ratio(totals['generated'],totals['service_s']),
                ttft_median_ms=statistics.median(ttft),
                ttft_p95_ms=sorted(ttft)[math.ceil(len(ttft)*.95)-1] if len(ttft)>=100 else None)

def check_status(r,ref,summary):
    """A standalone run has no control pairs. Preserve its observation-only status."""
    pairs=r['pairs']
    require(type(pairs) is list and r['comparison']==summary['comparison'] and
            r['status']==ref['status'],'inconsistent comparison or status')
    if r['comparison']=='standalone':
        require(not pairs and r['status']=='OBSERVATION_ONLY' and
                type(summary['parity_checks']) is int and summary['parity_checks']==0 and
                summary['intact_brackets'] is False and summary['eligible_for_confirmation'] is False,
                'standalone pilot has no brackets or promotion evidence')
    else:
        require(pairs and r['status']=='COLLECTED' and
                all(p['commits_match'] is True and p['diagnostic_match'] is True for p in pairs),
                'missing or mismatched comparison controls')

def read(root,ref,summary):
    path=Path(ref['path'])
    require(path.parent==root and path.resolve()==path and path.is_dir(),'foreign task lease')
    proof=paired_clock.regrade(root,path.name)
    r=get(path/'live.json')
    check_status(r,ref,summary)
    require(proof['live_sha256']==sha(path/'live.json')==ref['live_sha256'] and
            r['job']==ref['job']==proof['job'] and
            r['stock'] is True and
            r['split']==summary['split']=='pilot' and not r.get('natural_only',False) and
            r['route']==summary['route'] and r['comparison']==summary['comparison'] and
            same(r['wall'],ref['seconds']),'wrong, failed or reserved lease')
    for key,pin in r['evidence_sha256'].items():
        file=path/key
        require(file.is_file() and file.resolve()==file and file.is_relative_to(path)
                and '..' not in file.parts and sha(file)==pin,'bad evidence '+key)
    require({'tasks.jsonl','measurements.jsonl','task-summary.json','task-plan.json',
             'server.log','ready.frame','job.json'}<=r['evidence_sha256'].keys(),'incomplete task evidence')
    lines=(path/'tasks.jsonl').read_bytes().splitlines(keepends=True)
    require(len(lines)==len(ref['ordinals'])==len(r['attempts']),'incomplete task ledger')
    rows=[]
    for line,attempt,ordinal in zip(lines,r['attempts'],ref['ordinals'],strict=True):
        row=drain.strict_json(line)
        require(line==canonical(row)+b'\n' and hashlib.sha256(line[:-1]).hexdigest()==attempt['sha256']
                and row['ordinal']==attempt['ordinal']==ordinal and row['id']==attempt['id']
                and row['status']==attempt['status'] and row['arm']==attempt['arm'],'unbound task')
        rows.append(row)
    require(sha(path/'live.json')==ref['live_sha256'],'late lease change')
    begin,end=r['cpu_setup_ns']
    first,start,finish=[r[k] for k in ('client_started_epoch_ns','client_started_ns','final_ns')]
    require(all(type(x) is int for x in (begin,end,first,start,finish)) and 0<begin<=end<=start<finish
            and (finish-start)/1e9==r['wall'] and first==ref['started_epoch_ns']
            and first+(finish-start)==ref['final_epoch_ns'] and
            same(r['ledger_row']['created'],ref['created']) and same(r['ledger_row']['changed'],ref['drained']),
            'wrong collection window')
    return rows,dict(job=r['job'],pack=r['pack'],live_sha256=ref['live_sha256'],seconds=r['wall'],
                     setup_to_start_s=(start-begin)/1e9,setup_epoch_ns=first-(start-begin),
                     final_epoch_ns=first+finish-start,
                     paired_frames=proof['pulses'],pause_seconds=[x/1e9 for x in proof['pause_coverage_ns']],
                     peaks=r['peaks'],turns=r['native_count'])

def qualification(rows,s,distinct):
    expected=[(k,'pilot-'+k+'-'+format(i,'02d')) for k in
              ('fix','feature','tool','reason','document') for i in range(12)]
    return (s['comparison']=='standalone' and s['count']==s['expected']==distinct==60 and
            s['missing']==[] and [(t['kind'],t['id']) for t in rows]==expected and
            all(type(t['ordinal']) is int and t['ordinal']==k for k,t in enumerate(rows)) and
            len(set(t['arm'] for t in rows))==1)

def uncertainty(rows,wall):
    """Conditional task-mix intervals. A single thermal trajectory is still a single run."""
    budget=duration(wall)-sum(duration(r['end_to_end_s']) for r in rows)
    require(len(rows)==60 and len({r['id'] for r in rows})==60 and budget>=-1e-6,
            'bootstrap requires distinct, non-overlapping tasks')
    strata={}
    for r in rows:
        strata.setdefault(r['kind'],[]).append((int(r['solved']),int(r['solved'] and
                   r['kind'] in ('fix','feature')),r['end_to_end_s']))
    require(sorted(map(len,strata.values()))==[12]*5,'unbalanced task suite')
    rng=random.Random(1229)
    solved=[]
    coding=[]
    yield_all=[]
    yield_code=[]
    for _ in range(10_000):
        x=y=0
        t=max(0.0,budget)
        for kind in sorted(strata):
            for yes,code,seconds in rng.choices(strata[kind],k=12):
                x+=yes
                y+=code
                t+=seconds
        require(t>0,'empty resampled duration')
        solved.append(x/60)
        coding.append(y/24)
        yield_all.append(3600*x/t)
        yield_code.append(3600*y/t)
    def bounds(a):
        a.sort()
        return [a[249],a[9749]]
    return dict(seed=1229,replicates=10_000,method='nearest-rank 95%, task IDs within kind',
                conditions='One stock pilot. Same non-task time. No run-to-run estimate.',
                fixed_overhead_s=budget,solve_fraction=bounds(solved),coding_solve_fraction=bounds(coding),
                solved_per_inclusive_hour=bounds(yield_all),coding_per_inclusive_hour=bounds(yield_code))

def audit(root,report,pin):
    require(re.fullmatch('[a-f0-9]{64}',pin) and sha(report)==pin,'summary digest mismatch')
    s=get(report)
    require(s['ordered_inputs'] is True and not s['drift'] and s['promotion'] is False
            and s['regraded']==s['count']>0 and s['input_collections'],'unqualified regrade')
    rows=[]
    logs=[]
    for entry in s['input_collections']:
        chunk,info=read(root,entry,s)
        rows+=chunk
        logs.append(info)
    whole=metrics(rows)
    total=whole['counts']
    elapsed=sum(duration(x['seconds']) for x in logs)
    require(len(rows)==s['count'] and len(set(t['ordinal'] for t in rows))==len(rows)
            and len({x['job'] for x in logs})==len(logs) and len({x['pack'] for x in logs})==1
            and elapsed==s['elapsed_s'] and elapsed>0 and sum(x['turns'] for x in logs)==total['turns']
            and whole['statuses']==s['statuses'],'summary reconstruction')
    for k in ('solved','generated','retries','discarded','coding_tasks','coding_solved',
              'copy_taken','copy_offered','model_taken','model_offered'):
        require(same(s[k],total.get(k,0)),'summary count mismatch '+k)
    require(same(s['valid_calls'],total['calls']) and
            same(s['complete_tool_receipts'],total['tools_completed']),'tool count mismatch')
    require(s['reasoning_tokens']==total['reason_tokens'] and sha(report)==pin,'late summary change')
    complete=qualification(rows,s,whole['distinct'])
    require(all(a['final_epoch_ns']<=b['setup_epoch_ns'] for a,b in zip(logs,logs[1:])),
            'overlapping task collection clocks')
    overall=(logs[-1]['final_epoch_ns']-logs[0]['setup_epoch_ns'])/1e9
    require(overall+1e-6>=elapsed,'too short inclusive clock')
    require(total['end_to_end_s']<=elapsed+1e-6 and
            abs(total['end_to_end_s']-s['graded_seconds'])<1e-6,'missing or overlapping task seconds')
    return dict(schema=2,scope='stock pilot only',complete_standalone=complete,
                arms=sorted({t['arm'] for t in rows}),
                conditional_intervals=uncertainty(rows,overall) if complete else None,
                summary_sha256=pin,route=s['route'],experiment=s['comparison'],leases=logs,
                all=whole,by_kind={k:metrics([r for r in rows if r['kind']==k])
                                   for k in sorted({r['kind'] for r in rows})},
                supervised_wall_s=elapsed,supervised_emitted_ids_s=total['generated']/elapsed,
                setup_through_drain_s=overall,inclusive_emitted_ids_s=total['generated']/overall,
                verified_coding_per_inclusive_hour=3600*total.get('coding_solved',0)/overall if complete else None,
                solved_per_inclusive_hour=3600*total['solved']/overall if complete else None,
                verified_coding_per_supervised_hour=3600*total.get('coding_solved',0)/elapsed if complete else None,
                solved_per_supervised_hour=3600*total['solved']/elapsed if complete else None,
                promotion=False,certified=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('summary',type=Path)
    p.add_argument('pin')
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.summary,a.pin),sort_keys=True,allow_nan=False,indent=2))
