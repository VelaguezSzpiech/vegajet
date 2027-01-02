#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge real collector admission records against an in-memory CPU pulse series."""
import argparse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import BUCKET, canonical, live, require, strict_json, write
from diagnostic import diagnostic_attempt
from measurements import attempt as task_attempt
from run import batch_attempt
import admissions


class Routing:
    def __init__(self,body):
        self.body=body

    def __truediv__(self,key):
        require(key=='router.log','unexpected observer file')
        return self

    def open(self,mode):
        require(mode=='rb','unexpected write')
        return BytesIO(self.body)


def secondary(directory,route):
    stored=strict_json((directory/'live.json').read_bytes())
    require(stored.get('tasks_offline') and not stored['drained'],'CPU fixture expected')
    attempts=stored['attempts']
    raw=(directory/'router.log').read_bytes() if route=='router' else b''
    router=list(admissions.router_log(Routing(raw))) if raw else []
    frames=[t['temperature'] for t in attempts]+[t['session_admission']['temperature'] for t in attempts]
    frames.extend(r['temperature'] for r in router)
    frames.sort(key=lambda t:t[4])
    ready=[*frames[0][:4],frames[0][4]-1_000_000]
    child=ready[4]-200_000_000
    series=[[*ready[:4],child],ready]
    begin=round(attempts[0]['start']*1e9)
    end=round((attempts[-1]['start']+attempts[-1]['wall'])*1e9)
    for frame in [*frames,[*ready[:4],end+1_000_000]]:
        while frame[4]-series[-1][4]>250_000_000:
            series.append([*ready[:4],series[-1][4]+150_000_000])
        if frame!=series[-1]:
            series.append(frame)
    producer=''.join(f'HY41PULSE {i} {t} {t+1} {h} {j} {v} {state}\n'
                     for i,(h,j,v,state,t) in enumerate(series))
    producer=producer.replace('\n',f'\nHY41CHILD 0 {child} {child+2} {child+4} 20001\n',1)
    report=dict(stage='protocol',attempts=attempts,guard_sha256=live.attest.TIMED_GUARD,peaks=ready[:3],
        ready_monotonic_ns=ready[4],ready_temperature=ready,health_observed_ns=ready[4]+1000,
        hardware_interval_ns=[child-1,series[-1][4]+1000],collection_interval_ns=[begin-1,end+1])
    live.attest.pulses(report,producer)
    checked=admissions.bind(Routing(raw),report,route,producer)
    require(checked==len(router)+len(attempts),'wrong number of secondary admissions')
    faults=['health-value','health-stamp','health-outside','health-old','health-unpublished','foreign-child',
            'primary-missing','primary-late','primary-unpublished']
    if route=='router':
        faults.extend(('router-value','router-stamp','router-duplicate','router-missing','router-outside',
                       'router-text','router-order','router-truncated','router-unmatched','router-unpublished'))
    rejected=[]
    for fault in faults:
        bad=deepcopy(report)
        first=bad['attempts'][0]
        health=first['session_admission']
        body=raw
        if fault=='health-value':
            health['temperature'][2]-=1
        if fault=='health-stamp':
            health['temperature'][4]-=1
        if fault=='health-outside':
            health['observed_ns']=begin-1
        if fault=='health-old':
            health['temperature'][4]-=751_000_000
        if fault=='health-unpublished':
            health['observed_ns']=health['temperature'][4]
        if fault=='primary-missing':
            del first['observed_ns']
        if fault=='primary-late':
            first['observed_ns']=round(first['start']*1e9)+1
        if fault=='primary-unpublished':
            first['observed_ns']=first['temperature'][4]
        if fault=='foreign-child':
            bad['child_launch']['pid']+=1
        if route=='router':
            lines=raw.splitlines(True)
            parts=lines[0].split()
            if fault=='router-value':
                parts[4]=str(int(parts[4])-1).encode()
            if fault=='router-stamp':
                parts[6]=str(int(parts[6])-1).encode()
            if fault=='router-outside':
                parts[1]=str(first['intervals'][0][1]+1).encode()
            if fault=='router-unpublished':
                parts[1]=parts[6]
            lines[0]=b' '.join(parts)+b'\n'
            if fault=='router-duplicate':
                lines.append(lines[-1])
            if fault=='router-missing':
                lines.pop()
            if fault=='router-order':
                lines[0],lines[1]=lines[1],lines[0]
            if fault=='router-text':
                lines.append(b'unknown client text\n')
            if fault=='router-truncated':
                lines[-1]=lines[-1][:-1]
            if fault=='router-unmatched':
                first['intervals']=first['intervals'][1:]
            body=b''.join(lines)
        try:
            admissions.bind(Routing(body),bad,route,producer)
        except (ValueError,RuntimeError) as error:
            if fault.endswith('unpublished'):
                require('precedes producer publication' in str(error),'failed unintended producer gate')
            rejected.append(fault)
        else:
            raise AssertionError('unbound secondary admission '+fault)
    return dict(collector='session-'+route,rejected=rejected,additional_frames=checked)


def verify(label,attempt):
    """One correct producer frame, one earlier READY and a later frame covering the response."""
    temp=attempt['temperature']
    t=temp[4]
    begin,end=[round(x*1e9) for x in (attempt['start'],attempt['start']+attempt['wall'])]
    require(0<=begin-t<=750_000_000 and begin<end,'fixture admission age or interval')
    ready=[*temp[:4],t-1_000_000]
    sequence=[ready,temp]
    while sequence[-1][4]<=end:
        sequence.append([*temp[:4],sequence[-1][4]+150_000_000])
    pulses=''.join(f'HY41PULSE {i} {stamp} {stamp+1} {h} {j} {v} {state}\n'
                   for i,(h,j,v,state,stamp) in enumerate(sequence))
    report=dict(guard_sha256=live.attest.PULSE_GUARD,peaks=temp[:3],
        ready_monotonic_ns=ready[4],ready_temperature=ready,
        hardware_interval_ns=[ready[4]-1,sequence[-1][4]+1000],
        collection_interval_ns=[begin-1,end+1],attempts=[attempt])
    def audit(data):
        live.attest.pulses(data,pulses)
        require(data['pulses']['count']==len(sequence),'incomplete heartbeat replay')
    audit(deepcopy(report))
    failed=[]
    for fault in ('value','unknown','past','future','abbreviated','out-of-order','stale'):
        bad=deepcopy(report)
        row=bad['attempts'][0]
        if fault=='value':
            row['temperature'][2]-=1
        if fault=='unknown':
            row['temperature'][4]-=1
        if fault=='past':
            row['start']-=.01
        if fault=='future':
            row['wall']+=1.
        if fault=='abbreviated':
            bad['collection_interval_ns'][1]=begin
        if fault=='out-of-order':
            bad['attempts'].append(deepcopy(row))
        if fault=='stale':
            row['start']+=.751
            bad['collection_interval_ns'][1]+=751_000_000
            bad['hardware_interval_ns'][1]+=751_000_000
        try:
            audit(bad)
        except (ValueError,RuntimeError):
            failed.append(fault)
        else:
            raise AssertionError(f'accepted {label} {fault}')
    return dict(collector=label,rejected=failed)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('out','wire','protocol'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    require(all(p.resolve().is_relative_to((BUCKET/'tools').resolve()) for p in (a.out,a.wire,a.protocol)),
            'private CPU control directories required')
    results=[]
    def first(path):
        with path.open('rb') as f:
            return strict_json(next(f))
    for route in ('direct','router'):
        task=a.wire/(route+'-T02')
        row=first(task/'tasks.jsonl')
        proof=first(task/'measurements.jsonl')
        summary=task_attempt(row,proof)
        stored=strict_json((task/'live.json').read_bytes())
        require(stored.get('tasks_offline') and canonical(stored['attempts'][0])==canonical(summary),
                'unmatched CPU task fixture')
        results.append(verify('T02-'+route,summary))
        results.append(secondary(task,route))
        results.append(secondary(a.wire/(route+'-pilot'),route))
        folder=a.wire/(route+'-diagnostic')
        row=first(folder/'diagnostic.jsonl')
        results.append(verify('small-diagnostic-'+route,diagnostic_attempt(row)))
    protocol=a.protocol/'all'
    require(strict_json((protocol/'protocol-plan.json').read_bytes())['scope']=='OFFLINE FIXTURE',
            'CPU protocol fixture required')
    observed=set()
    for path in sorted(protocol.glob('batch-*.json')):
        if path.name.endswith('-wire.json'):
            continue
        data=strict_json(path.read_bytes())
        row=data['rows'][0]
        label=row['route']+'-'+row['arm']
        if label not in observed and row['arm'] in ('tool-stream-retries-1','disconnect'):
            observed.add(label)
            results.append(verify(label,batch_attempt(path.stem,data)))
    require(len(observed)==4,'missing coverage of both routes and workloads')
    for route in ('direct','router'):
        items=strict_json((protocol/('admission-'+route+'.json')).read_bytes())
        results.append(verify('HTTP400-'+route,items[0]))
    out=dict(scope='CPU ADMISSION LOGIC ONLY',observed_collector_inputs=len(results),promotion=False,
             device_access=False,model_measurements=0,negative_cases=sum(len(r['rejected']) for r in results),
             controls=results,status='PASS')
    write(a.out,out)
    print(json.dumps({k:v for k,v in out.items() if k!='controls'}))


if __name__=='__main__':
    main()
