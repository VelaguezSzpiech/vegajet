#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline, independent route equivalence across two actual guarded diagnostic leases."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import ARCHIVE, BUCKET, PILOT, canonical, digest, require, reviewed, sha, strict_json, write, weight_kind
from capture import records
import diagnostic

FIELDS=('ordinal','kind','i','mode','request_sha256','prompt','prompt_sha256','solved','calls',
        'reasoning_tokens','invalid_tool','visible','generated','eos','native_end','rank_sha256',
        'native_ids_sha256','finish','calls_sha256','answer_sha256')


def commitments(rows,traces,route):
    out=[]
    for row,tr in zip(rows,traces,strict=True):
        require(row['route']==route and row['case']==tr['case'] and row['rank_sha256']==digest(tr['rows'])
                and row['native_end']==tr['end'] and row['event_sha256']==tr['event_sha256'] and
                row['proposals']==tr['proposal_counts'] and row['copy_sha256']==tr['copy_sha256'],
                'diagnostic route/native binding')
        retain=lambda d,skip:{k:v for k,v in (d or {}).items() if k not in skip}
        record={k:row[k] for k in FIELDS if k in row}
        record.update(begin=tr['begin'],state=tr['diagnostic_sha256'],cancel=tr['prefill_cancel'],
                      proposals=retain(row['proposals'],('case','receipt_sha256')),
                      counters=retain(tr['counter'],('case','sha256')))
        out.append(record)
    return out


def same_weights(pin,stock,direct,router):
    kind=weight_kind(pin,stock)
    require(all(report['pack']==pin and report['stock'] is stock and report.get('weight_kind')==kind
                for report in (direct,router)), 'mixed diagnostic releases or weight arms')
    return kind


def split_timing(row):
    """Keep the five slowest draft-step locations as timing evidence.

    tools/hy41_engine_rows.inc sorts t_steps by elapsed time and prints
    up to five records from the end. Their positions need not be the same
    across launches. The individual measurements have passed the native
    proposal receipt checks. Preserve all counter values that describe work.
    """
    counters=row.get('counters')
    if type(counters) is not dict or 'positions' not in counters:
        require(type(counters) is not dict or not counters.get('steps'),'missing draft timing evidence')
        return row,[]
    deterministic=dict(counters)
    positions=deterministic.pop('positions')
    n=deterministic['steps']
    first=row['begin']['prompt']
    until=first+min(row['native_end']['count']-1,row['begin']['budget']-2)
    require(type(n) is int and n>=0 and type(positions) is list and
            all(type(p) is int and first<=p<until for p in positions)
            and len(positions)==len(set(positions))==min(5,n),'bad draft timing evidence')
    return dict(row,counters=deterministic),positions

def pair(direct,router,start,count):
    rows=[]
    for ordinal,a,b in zip(range(start,start+count),direct,router,strict=True):
        require(a['ordinal']==b['ordinal']==ordinal,'diagnostic route ordinal')
        require(all(type(row[k]) is bool for row in (a,b) for k in ('solved','invalid_tool')),
                'invalid diagnostic result type')
        left,ta=split_timing(a)
        right,tb=split_timing(b)
        delta=sorted(k for k in left.keys()|right.keys()
                     if k not in left or k not in right or canonical(left[k])!=canonical(right[k]))
        # Both top-five timing samples must fit within the very same set
        # of actual draft positions. At <=5 steps only their order can vary.
        if not delta and len(set(ta)|set(tb))>left['counters'].get('steps',0):
            delta.append('draft_position_union')
        rows.append(dict(ordinal=ordinal,kind=a['kind'],mode=a['mode'],exact=not delta,
                         different_fields=delta,direct_sha256=digest(left),router_sha256=digest(right),
                         direct_full_sha256=digest(a),router_full_sha256=digest(b),
                         slowest_positions=dict(direct=ta,router=tb),
                         direct_solved=a['solved'],router_solved=b['solved'],
                         invalid_tool=a['invalid_tool'] or b['invalid_tool']))
    return dict(count=len(rows),exact=bool(rows) and all(t['exact'] for t in rows),
                different_timing_positions=sum(x['slowest_positions']['direct']!=x['slowest_positions']['router']
                                               for x in rows),
                direct_solved=sum(t['direct_solved'] for t in rows),
                router_solved=sum(t['router_solved'] for t in rows),
                invalid_tool_pairs=sum(t['invalid_tool'] for t in rows),pairs=rows)


def archive(folder,arm):
    rows=[strict_json(raw) for raw in (folder/diagnostic.FILES[1]).read_bytes().splitlines()]
    native=list(records((folder/'server.log').read_text(),arm))
    return rows,native


def preserved(folder):
    files=[*diagnostic.FILES,'live.json','server.log','ready.json','job.json','plan.json']
    return {f:sha(folder/f) for f in files}


def verify(a,route,folder):
    require(folder.resolve().parent==BUCKET.resolve() and not folder.is_symlink(),'unexpected lease path')
    before=preserved(folder)
    summary=a.out/(route+'-regraded.json')
    options=SimpleNamespace(pin=a.pin,route=route,out=summary,trace=a.trace,start=0,count=120,
                  ctx=262144,overlay=False,stage='protocol',prefix_ram=False,reset=True,experiment=PILOT,
                  blocks=1,arm='stock',split='pilot',cold=False,summarize=[folder],q08=a.q08)
    diagnostic.select_weights(options)
    with redirect_stdout(StringIO()):
        diagnostic.summarize(options)
    observed=strict_json(summary.read_bytes())
    require(observed['regraded']==a.count and observed['route']==route and
            observed['weights']==weight_kind(a.pin,not options.overlay) and observed['task_credit'] is False and
            observed['inputs']=={str(folder):before['live.json']},'unexpected diagnostic scope')
    arm=(reviewed(a.pin)['archive']/'build/engines/hy41/arm.txt').read_text().strip()
    rows,native=archive(folder,arm)
    report=strict_json((folder/'live.json').read_bytes())
    require(preserved(folder)==before and report['route']==route,'lease changed during regrade')
    return commitments(rows,native,route),report,dict(summary_sha256=sha(summary),files=before)


def challenge(a):
    require(a.fixture.resolve().is_relative_to((BUCKET/'tools').resolve()),
            'only scripted controlled fixtures')
    arm=(ARCHIVE/'build/engines/hy41/arm.txt').read_text().strip()
    sides=[]
    for route in ('direct','router'):
        folder=a.fixture/(route+'-diagnostic')
        info=strict_json((folder/'live.json').read_bytes())
        require(strict_json((folder/'diagnostic-plan.json').read_bytes())['scope']=='fixture' and
                info['scope']=='SYNTHETIC CPU ONLY' and info['status']=='FIXTURE' and
                info['drained'] is False and 'job' not in info,'live input in fixture mode')
        rows,traces=archive(folder,arm)
        sides.append(commitments(rows,traces,route))
    left,right=sides
    full=pair(left,right,0,120)
    require(full['exact'] and full['direct_solved']==full['router_solved']==120,
            'scripted controls disagree')
    left,right=left[:8],right[:8]
    require(pair(left,right,0,8)['exact'],'smoke alignment')
    rejected=[]
    trial=deepcopy(right)
    sample=trial[0]
    sample['begin']=dict(sample['begin'],prompt=128,budget=512)
    sample['native_end']=dict(sample['native_end'],count=42)
    sample['counters']=dict(sample['counters'],steps=3,positions=[128,131,134])
    moved=deepcopy(trial)
    moved[0]['counters']['positions'].reverse()
    order=pair(trial,moved,0,8)
    require(order['exact'] and order['different_timing_positions']==1 and
            order['pairs'][0]['direct_full_sha256']!=order['pairs'][0]['router_full_sha256'],
            'lost timing-only change')
    moved[0]['counters']['positions'][-1]=130
    drift=pair(trial,moved,0,8)
    require(not drift['exact'] and drift['pairs'][0]['different_fields']==['draft_position_union'],
            'accepted more draft positions than steps')
    rejected.append('draft_position_union')
    for bad in ([127,130,131],[128,130,169],[128,130,130],[128,130],[128,130,True]):
        moved[0]['counters']['positions']=bad
        try:pair(trial,moved,0,8)
        except ValueError:rejected.append('slowest_step')
        else:raise AssertionError('unsafe draft timing sample')
    for key in ('request_sha256','prompt','prompt_sha256','rank_sha256','native_ids_sha256','finish','calls',
                'calls_sha256','answer_sha256','reasoning_tokens','generated','eos','native_end',
                'invalid_tool','solved','begin','state','cancel','proposals','counters'):
        modified=deepcopy(right)
        modified[-1][key]=not modified[-1][key] if key in ('solved','invalid_tool') else 'wrong'
        try:
            result=pair(left,modified,0,8)
        except (ValueError,TypeError):
            require(key in ('native_end','begin'),'unexpected validation failure')
            rejected.append(key)
            continue
        require(not result['exact'] and result['pairs'][-1]['different_fields']==[key],'missed route drift')
        rejected.append(key)
    for name,bad in (('short',right[:-1]),('extra',right+right[:1]),('reverse',right[::-1])):
        try:
            pair(left,bad,0,8)
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError('unsafe scope '+name)
    wrong=deepcopy(right)
    wrong[6].update(solved=False,finish='invalid',invalid_tool=True)
    test=pair(wrong,wrong,0,8)
    require(test['exact'] and test['invalid_tool_pairs']==1 and test['direct_solved']==7,
            'matching tool failures must not receive grade credit')
    return dict(status='PASS',scope='scripted diagnostic equivalence checks only',
                full_pairs=120,smoke_pairs=8,rejected=rejected,model_measurements=0,
                device_access=False,promotion=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--pin')
    parser.add_argument('--q08',choices=('stock','full'))
    parser.add_argument('--direct',type=Path)
    parser.add_argument('--router',type=Path)
    parser.add_argument('--trace',type=int,choices=(1,2),default=1)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--count',type=int,default=8)
    parser.add_argument('--fixture',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and not a.out.exists(),
            'private new report directory required')
    a.out.mkdir(mode=0o700)
    if a.fixture:
        require(not any((a.pin,a.direct,a.router,a.q08)),'do not mix live and scripted evidence')
        result=challenge(a)
    else:
        require(a.pin and a.direct and a.router and 0<=a.start<120 and 0<a.count<=120-a.start,
                'paired leases with a preselected range required')
        left,x,xa=verify(a,'direct',a.direct)
        right,y,ya=verify(a,'router',a.router)
        name=same_weights(a.pin,a.q08!='full',x,y)
        require(x['job']!=y['job'],'shared or repeated diagnostic lease')
        last=(0,0)
        for report in sorted([x,y],key=lambda r:r['client_started_epoch_ns']):
            last=diagnostic.chronology(last,report)
        result=pair(left,right,a.start,a.count)
        result.update(status='MATCH' if result['exact'] else 'HOLD_DRIFT',
                      scope='regraded matching request range across two independent diagnostic launches',
                      weights=name,task_credit=False,
                      pin=a.pin,direct=xa,router=ya,promotion=False,
                      same_model_successes=sum(p['direct_solved'] and p['router_solved'] and p['exact']
                                               for p in result['pairs']))
    result.update(checker_sha256=sha(Path(__file__)))
    write(a.out/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('pairs','direct','router')}))
    return int(result['status']=='HOLD_DRIFT')


if __name__=='__main__':
    sys.exit(main())
