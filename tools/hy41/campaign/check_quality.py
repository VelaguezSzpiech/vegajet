#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only fault injection at retained T-series boundaries. No lease, listener or generation."""
import argparse
from copy import deepcopy
from fnmatch import fnmatch
import json
import re
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import (ARCHIVE, BUCKET, PILOT, canonical, digest, identities, launch_sources, live, paired, require,
                    selections, sha, strict_json, write)
from capture import audit_events, parse as native_records
from collect import parity, prior, remaining
import collect
import endpoints
from diagnostic import schedule, score, check_times, chronology
from endpoints import trusted_lease
import measurements
from tasks.offline import execute, options
from regrade import Replay
import scoring
from transcript import snapshot

BUILD = ARCHIVE/'build/engines/hy41'
FAILED = []


def denied(label,fn):
    try:
        fn()
    except (ValueError,RuntimeError):
        require(label not in FAILED,'duplicate fault')
        FAILED.append(label)
        return
    raise AssertionError('accepted invalid evidence '+label)


class Memory:
    """No modified lease data or generated workload outcome can be read from disk."""
    def __init__(self, source):
        self.items = {p.name:p.read_bytes() for p in source.iterdir() if p.is_file() and p.name!='live.json'}

    def __truediv__(self,key):
        return SimpleNamespace(name=key, is_file=lambda:key in self.items, is_symlink=lambda:False,
              read_bytes=lambda:self.items[key],read_text=lambda:self.items[key].decode())

    def glob(self,pattern):
        return (self/key for key in self.items if fnmatch(key,pattern))


def lease():
    # Verify an unaltered historical raw TP3 transcript before using its hardware
    # readings. The historical turn was a one-token postboot observation. It is
    # categorically ineligible as a model quality measurement.
    source = BUCKET/'afterpower1'
    r = strict_json((source/'live.json').read_bytes())
    original = (source/'server.log').read_text()
    require(sha(source/'server.log')==r['server_sha256'] and r['stage']=='postboot'
            and r['status']=='OBSERVATION_ONLY' and r['drained'] is True,'wrong archive')
    a = options(source)
    a.seconds, a.prefix_ram = int(r['command'][2]),False
    c = SimpleNamespace(a=a, report=deepcopy(r),frozen_files=r['receipt_sha256'],
                        port=int(r['command'][6]),_source_sha=r['source_sha256'])
    (original_live,)=[Path(k) for k in r['input_hashes'] if k.endswith('/campaign/live.py')]
    snapshot(c,original,ARCHIVE,original_live.parent)
    live.attest.telemetry(c.report,original)
    stamp = c.report['ready_monotonic_ns']
    require(c.report['telemetry_samples']>=6 and c.report['peaks']==r['peaks'],'invalid archived samples')
    files = Memory(source)
    identity = identities(BUILD,ARCHIVE/'assets.json',a)
    # Adapt duration and source bindings in RAM only. No QUEUE event, task
    # identity, measured claim, or new live.json is ever issued by this test.
    plan = strict_json(files.items['plan.json'])
    ledger = strict_json(files.items['job.json'])
    plan['command'][2],ledger['max_sec']='900',900
    a.sources=launch_sources(ARCHIVE)
    hashes=live.attest.manifest(c,live.PROJECT,ARCHIVE,live.HERE)
    plan.update(stage='protocol',source_sha256=live.SOURCE_SHA,input_hashes={
        str(live.PACK/Path(k).relative_to(ARCHIVE)) if Path(k).is_relative_to(ARCHIVE) else k:v
        for k,v in hashes.items()})
    files.items.update({'plan.json':canonical(plan),'job.json':canonical(ledger)})
    sample=deepcopy(c.report)
    first=round(sample['attempts'][0]['start']*1e9)
    last=round((sample['attempts'][-1]['start']+sample['attempts'][-1]['wall'])*1e9)
    # This historical run predates the added start tap. Bind a synthetic
    # start to this in-memory unit test only. The original archive is untouched.
    plan['client_started_s']=first/1e9-r['ready_seconds']-.001
    files.items['plan.json']=canonical(plan)
    sample.update(collection_interval_ns=[first,last],client_started_s=plan['client_started_s'])
    sample.update(command=plan['command'],stage=plan['stage'],ledger_row=ledger,
        source_sha256=plan['source_sha256'],input_hashes=plan['input_hashes'],
        frozen=identity['manifest'],comparison=PILOT,route='direct',split='pilot',attempts=[])
    # Challenge the newer dual-clock checks using the old real wall/monotonic
    # series. This deliberately does not convert it to a new channel transcript.
    frames=[sample['launch']['initial']]+[strict_json(line.split(' ',2)[2])
            for line in original.splitlines() if line.startswith(('HY41 hardware ','HY41 final '))]
    begin_ns=round(sample['client_started_s']*1e9)
    ready_ns=first-1_000_000
    epoch_delta=round(frames[0]['epoch']*1e9)-frames[0]['monotonic_ns']
    clocks=dict(sample,launch=dict(sample['launch'],channels=1),
                client_started_ns=begin_ns,client_started_epoch_ns=begin_ns+epoch_delta,
                client_started_s=begin_ns/1e9,ready_seconds=(ready_ns-begin_ns)/1e9,
                ready_ns=ready_ns,ready_epoch_ns=ready_ns+epoch_delta)
    live.attest.clocks(clocks,frames)
    for kind in ('shift-start','wrong-lease','over-duration','wrong-ready','unstable-offset'):
        invalid=deepcopy(clocks)
        if kind=='shift-start':
            n=frames[0]['monotonic_ns']
            invalid.update(client_started_s=n/1e9,client_started_ns=n,ready_seconds=(ready_ns-n)/1e9)
        if kind=='wrong-lease':
            for k in ('created','changed'):
                invalid['ledger_row'][k]-=120
        if kind=='over-duration':
            invalid['ledger_row']['max_sec']=1
        if kind=='wrong-ready':
            invalid['ready_seconds']+=.01
        if kind=='unstable-offset':
            invalid['ready_epoch_ns']+=150_000_000
        denied('paired-clock-'+kind,lambda:live.attest.clocks(invalid,frames))
    def inspect(f,report,*,historical=True):
        # Recompute dependent hashes to exercise semantic checks rather than the
        # first generic changed-file error.
        hashes={k:sha(f/k) for k in report['evidence_sha256']}
        report.update(evidence_sha256=hashes,server_sha256=hashes['server.log'],
                      receipt_sha256={k:hashes[k] for k in report['receipt_sha256']})
        if historical:
            # Only the historical in-memory baseline resolves the repository
            # adapter key to that host's archived copy. Production sees the
            # current repository and rejects this mixed launch below.
            with patch.object(endpoints,'HY',live.BUILD):
                return trusted_lease(f,report,identity,['turn-000.json'])
        return trusted_lease(f,report,identity,['turn-000.json'])
    denied('mixed-launch-adapter',lambda:inspect(files,deepcopy(sample),historical=False))
    require(inspect(files,deepcopy(sample))==c.port,'lease binding rejected reference')
    lines=original.splitlines(True)
    pos=[i for i,line in enumerate(lines) if line.startswith('HY41 hardware ')]
    for name in ('empty','gap','reversed','inventory','corrected','uncorrectable','clock','watt',
                 'hot','ready','source','unbound','foreign_ledger','reported_peak','reported_count',
                 'reported_ready','reported_interval','guard','pulses','collection','unmonitored','fake_ready',
                 'erased-start','late-start'):
        f,rep=deepcopy(files),deepcopy(sample)
        text=list(lines)
        idx=pos[len(pos)//2]
        row=strict_json(lines[idx][len('HY41 hardware '):])
        card=row['cards'][0]
        if name=='empty':
            for n in pos:
                text[n]=''
        elif name=='gap':
            for n in pos[1:5]:
                text[n]=''
        elif name=='ready':
            ready=strict_json(f.items['ready.json'])
            ready['health']['temperature'][4]=c.report['hardware_interval_ns'][1]+1
            f.items['ready.json']=canonical(ready)
        elif name=='source':
            p=deepcopy(plan)
            p['input_hashes'][str(live.HERE/'proposals.py')]='0'*64
            rep['input_hashes']=p['input_hashes']
            f.items['plan.json']=canonical(p)
        elif name=='unbound':
            rep['receipt_sha256'].pop('ready.json')
        elif name=='foreign_ledger':
            rep['ledger_row']['cards']=[0,1]
            f.items['job.json']=canonical(rep['ledger_row'])
        elif name=='reported_peak':
            rep['peaks'][0]+=1
        elif name=='reported_count':
            rep['telemetry_samples']-=1
        elif name=='reported_ready':
            rep['ready_monotonic_ns']+=1
        elif name=='reported_interval':
            rep['hardware_interval_ns'][1]-=1
        elif name=='guard':
            rep['guard_sha256']='0'*64
        elif name=='pulses':
            rep['pulses']=dict(count=3)
        elif name=='collection':
            rep.pop('collection_interval_ns')
        elif name=='unmonitored':
            rep['collection_interval_ns'][1]=rep['hardware_interval_ns'][1]+1
        elif name=='fake_ready':
            rep['ready_temperature'][0]+=1
        elif name=='erased-start':
            rep['client_started_s']=rep['collection_interval_ns'][0]/1e9
        elif name=='late-start':
            rep['client_started_s']=rep['hardware_interval_ns'][0]/1e9+1.
            f.items['plan.json']=canonical(dict(plan,client_started_s=rep['client_started_s']))
        else:
            if name=='reversed': row['monotonic_ns']=stamp-1
            if name=='inventory': row['cards'].reverse()
            if name=='corrected': card['errors']['umc']['ce']+=1
            if name=='uncorrectable': card['errors']['gfx']['ue']=1
            if name=='clock': card['sclk']=0
            if name=='watt': card['watts']=201
            if name=='hot': card['mem_mC']=72000
            text[idx]='HY41 hardware '+canonical(row).decode()+'\n'
        f.items['server.log']=''.join(text).encode()
        denied('lease-'+name,lambda:inspect(f,rep))
    return dict(archive=source.name,sha256=sha(source/'server.log'),samples=c.report['telemetry_samples'])


def admission_cost(dest):
    """Three intact legs followed by a 20 s cooling wait across the reserve."""
    dest.mkdir(mode=0o700)
    saved=[]
    c=SimpleNamespace(report=dict(attempts=[1,2,3]),end=710.0,
                      a=SimpleNamespace(cold=False,out=dest),bind=saved.append)
    with patch.object(collect.time,'monotonic',return_value=120.):
        denied('cooling-lease-expiry',lambda:collect.admitted(c,False,3,dict(arm='stock'),
               [50,55,113,0,119999999999],[100000000000,100000000001,120000000000],100.,100.))
    require(saved==['admission-incomplete.json'],'pending admission receipt not bound')
    pending=strict_json((dest/saved[0]).read_bytes())
    require(c.report['pending_admission']==pending and pending['credit'] is False
            and pending['ordinal']==3 and pending['observed_s']-pending['arrival_s']==20
            and pending['remaining_s']==590 and len(c.report['attempts'])==3,
            'pending admission cost or prior attempts changed')
    denied('cooling-file',lambda:collect.complete_admission(dest,{}))
    denied('cooling-report',lambda:collect.complete_admission(dest.parent,c.report))
    row=dict(temperature=[50,55,113,0,999999999],observed_ns=1000000000,start=1.0,
             route='direct',router_wait='direct',invalid_tool=False,queue_ms=1.,wall_s=.1)
    check_times(row)
    denied('diagnostic-queue',lambda:check_times(dict(row,queue_ms=60000)))
    denied('diagnostic-wait',lambda:check_times(dict(row,route='router')))
    denied('diagnostic-early',lambda:check_times(dict(row,observed_ns=999999998)))
    report=dict(ledger_row=dict(created=1,changed=1),client_started_epoch_ns=1000000010,
                client_started_ns=150,final_ns=180)
    last=chronology((0,0),report)
    chronology(last,dict(report,client_started_epoch_ns=1000000041))
    denied('diagnostic-same-second',lambda:chronology(last,dict(report,client_started_epoch_ns=1000000039)))


def controls(folder):
    def read(sub,file='tasks.jsonl'):
        return [strict_json(line) for line in (folder/sub/file).read_bytes().splitlines()]
    row, = read('first')
    clock, = read('first','measurements.jsonl')
    measurements.check(row,clock)
    for name in ('short','tokenizer','turn','session','order','cpu','temperature','transfer','elapsed',
                 'truncate-clock','alter-tap','erase-cooling','erase-grade','drop-grade','early-grade'):
        r,p=deepcopy(row),deepcopy(clock)
        if name=='short':
            r['request_s']=r['wall_s']=r['end_to_end_s']=r['observations'][0]['session_wall_s']/2
        if name=='tokenizer':
            r['turns'][0]['tokenizer_cpu_ns']=int(r['request_s']*1e9)+10_000_000
        if name=='turn':
            r['turns'][0]['tokenizer_cpu_ns']+=1
        if name=='session':
            p['sessions'][0][1]+=100000
        if name=='order':
            p['ready_s']=p['graded_s']
        if name=='cpu':
            p['renderer'][0]['cpu1']=p['renderer'][0]['cpu0']
        if name=='temperature':
            r['temperature'][4]=1
        if name=='transfer':
            delta=r['turns'][0]['tokenizer_cpu_ns']-1
            require(delta>0,'unmeasurably short test')
            for item in (r['turns'][0],p['renderer'][0]):
                item['tokenizer_cpu_ns']-=delta
                item['render_ns']+=delta
        if name=='elapsed':
            delay=paired.LIMITS['seconds']+1.
            r['end_to_end_s']+=delay
            r['grade_overhead_s']+=delay
            p['graded_s']+=delay
            p['trial'][-1]+=delay
            p['sessions'][-1]=[v+int(delay*1e9) for v in p['sessions'][-1]]
        if name=='truncate-clock':
            p['trial']=[p['trial'][0],p['trial'][-1]]
        if name=='alter-tap':
            p['trial'][1]=p['trial'][0]
        if name=='erase-cooling':
            p['arrivals_s']=p['ready_s']
            r.update(cooling_s=0.,end_to_end_s=p['graded_s']-p['ready_s'])
        if name=='erase-grade':
            p['graded_s']=p['trial'][-1]
            r.update(end_to_end_s=p['graded_s']-p['arrivals_s'],
                     grade_overhead_s=max(0.,p['graded_s']-p['ready_s']-r['request_s']))
        if name=='drop-grade':
            p['grading']=[]
        if name=='early-grade':
            p['grading'][0][0]=p['outer_ns'][2]
        denied('clock-'+name,lambda:measurements.check(r,p))
    parents=strict_json((folder/'remaining'/'task-plan.json').read_bytes())['resumed']
    collect.parents(folder/'remaining',parents)
    for field in ('path','live_sha256','job','ordinals','started_epoch_ns','final_epoch_ns'):
        different=deepcopy(parents)
        different[0][field]='foreign-parent'
        denied('lineage-'+field,lambda:collect.parents(folder/'remaining',different))
    denied('lineage-skipped',lambda:collect.parents(folder/'remaining',[]))
    denied('lineage-extra',lambda:collect.parents(folder/'remaining',parents*2))
    cold,=read('cold')
    proof,=read('cold','measurements.jsonl')
    start,arrive,end=[proof[k] for k in ('start_s','arrivals_s','graded_s')]
    audit=dict(client_started_s=start,ready_seconds=(arrive-start)/2,
               hardware_interval_ns=[round((start+.001)*1e9),round((end+.01)*1e9)],
               collection_interval_ns=[round(arrive*1e9)-1,round((end+.001)*1e9)],
               ready_monotonic_ns=round((start+.001)*1e9),wall=end-start+.02)
    memory=SimpleNamespace(read_bytes=lambda:canonical(proof))
    measurements.retained(memory,[cold],audit)
    summary_ns=round(end*1e9)+200_000
    observed=dict(audit,quality=dict(summary_ns=summary_ns,elapsed_s=summary_ns/1e9-start))
    measurements.retained(memory,[cold],observed)
    observed['quality']['elapsed_s']+=.0001
    denied('summary-within-wall',lambda:measurements.retained(memory,[cold],observed))
    warm=dict(cold,cold=False,startup_s=0.,wall_s=cold['request_s'],
              end_to_end_s=cold['end_to_end_s']-cold['startup_s'])
    denied('warm-start-before-callback',lambda:measurements.retained(memory,[warm],audit))
    tiny=deepcopy(audit)
    tiny['collection_interval_ns'][1]=tiny['collection_interval_ns'][0]+1
    denied('shrink-collection',lambda:measurements.retained(memory,[cold],tiny))
    proof['start_s']=arrive
    startup=cold['startup_s']
    cold.update(startup_s=0.,wall_s=cold['wall_s']-startup,end_to_end_s=cold['end_to_end_s']-startup)
    denied('cold-start-unbilled',lambda:measurements.retained(memory,[cold],audit))
    for name in ('first','Q08-True'):
        rows=read(name)
        log=(folder/name/'server.log').read_text()
        identity=strict_json((folder/name/'task-plan.json').read_bytes())['identity']
        audit_events(rows,log,identity)
        if name=='first':
            for case in ('unreported','impossible','unsupported-router'):
                data=deepcopy(rows)
                observation=data[0]['observations'][0]
                if case=='unreported':
                    observation['timings'].pop('queue_ms')
                if case=='impossible':
                    observation['timings']['queue_ms']=60000+1000*observation['session_wall_s']
                if case=='unsupported-router':
                    observation['router_wait']=0
                denied('queue-'+case,lambda:audit_events(data,log,identity))
        altered=(log+'\nOVERLAY on: 1 tensors, 32 bytes\n' if name=='first' else
                 log.replace('OVERLAY served:','dropped coverage:',1))
        denied('weights-'+name,lambda:audit_events(rows,altered,identity))
    prefill=folder/'prefill-timeout'
    fake=read('prefill-timeout')
    log=(prefill/'server.log').read_text()
    identity=strict_json((prefill/'task-plan.json').read_bytes())['identity']
    identity['marked_prefill']=False
    audit_events(fake,log,identity,offline=True)
    denied('raw5-cannot-emit-prefill',lambda:audit_events(fake,log,identity))
    denied('prefill-pipe-only',lambda:audit_events(fake,log.split('HY41V2 PREFILL_CANCEL')[0],
                                                   identity,offline=True))
    marker,=[x for x in log.splitlines(True) if x.startswith('HY41V2 PREFILL_CANCEL')]
    denied('prefill-unmarked',lambda:audit_events(fake,log.replace(marker,''),identity,offline=True))
    for tag,malformed in (('unaligned','groups at=1'),('unexpected-reader','reader at=64')):
        forged=log.replace('phase=groups at=0','phase='+malformed)
        require(forged!=log,'invalid boundary control')
        denied('prefill-'+tag,lambda:list(native_records(forged)))
    reader=re.sub(r' prompt=\d+ ', ' prompt=512 ',log).replace('phase=groups at=0','phase=reader at=128')
    valid,=native_records(reader)
    require(valid['prefill_cancel']==dict(phase='reader',at=128),'wrong reader control')
    denied('prefill-unaligned-reader',lambda:list(native_records(reader.replace('reader at=128','reader at=64'))))
    head,=filter(lambda line:line.startswith('HY41V2 BEGIN'),log.splitlines(True))
    record,=native_records(log)
    prompt=record['begin']['prompt']
    name=record['case']
    far=log.replace(f'prompt={prompt} ','prompt=512 ')
    denied('prefill-missing-reader',lambda:list(native_records(far)))
    short=(head+f'HY41V2 ROW case={name} at={prompt} id=1 r0=3f800000:1 r1=00000000:40320 r2=00000000:80576\n'
           +f'HY41V2 END case={name} count=1 reason=cancelled offered=0 taken=0\n')
    require(len(list(native_records(short)))==1,'one-token cancellation control')
    denied('single-commit-offer',lambda:list(native_records(short.replace('offered=0','offered=1'))))
    control=read('T02')
    proofset=read('T02','measurements.jsonl')
    def replay(proofs):
        memory=SimpleNamespace(read_bytes=lambda:b'\n'.join(canonical(p) for p in proofs))
        return measurements.retained(memory,control)
    replay(proofset)
    for tag,i,j in [('same-task',0,1),('next-task',1,0)]:
        changed=deepcopy(proofset)
        previous=changed[i]['renderer'][j-1] if j else changed[i-1]['renderer'][-1]
        now=changed[i]['renderer'][j]
        shift=now['cpu0']-previous['cpu1']+1
        now['cpu0']-=shift
        now['cpu1']-=shift
        now['phases']=[x-shift for x in now['phases']]
        denied('cpu-reset-'+tag,lambda:replay(changed))
    changed=deepcopy(proofset)
    sample=changed[0]['renderer'][1]
    changed[0]['trial'][2]=(sample['begin']+sample['end'])/2e9
    denied('deadline-during-next-render',lambda:replay(changed))
    violated=deepcopy(proofset)
    violated[-1]['trial'].pop(-2)
    unearned=deepcopy(control[-1])
    unearned['status']='invalid'
    denied('missing-last-observation',lambda:measurements.check(unearned,violated[-1]))
    plan=strict_json((folder/'T02'/'task-plan.json').read_bytes())['identity']
    log=(folder/'T02'/'server.log').read_text()
    slots={i:(i,c,s) for i,c,s in selections('T02',plan['blocks'],None)}
    wrong=deepcopy(control)
    wrong[0]['observations'][0]['route']='raw'
    denied('tool-to-raw',lambda:Replay(BUILD/'tokenizer.json').collection(wrong,slots,log,plan))
    for comparison in ('T01-route','T02'):
        rows=read('T02')
        if comparison=='T01-route':
            rows=[deepcopy(row) for _ in range(3)]
            for i,r in enumerate(rows):
                r.update(arm=('high','route','high')[i],ordinal=i,comparison=comparison)
        require(all(p['diagnostic_match'] for p in parity(rows)),'drift in reference')
        for field in ('rank_sha256','native_ids_sha256','diagnostic_sha256'):
            changed=deepcopy(rows)
            changed[1]['observations'][0][field]='0'*64
            require(any(not p['diagnostic_match'] for p in parity(changed)),'silent effective arm mismatch')
            FAILED.append('effective-'+comparison+'-'+field)
    m,cases=schedule()
    _,_,q,expected=next(t for t in cases if t[0]=='tool')
    function=dict(name=q['tools'][0]['function']['name'],arguments=canonical(expected).decode())
    msg=dict(content=None,tool_calls=[dict(id='fixture',type='function',function=function)])
    require(score(m,'tool',expected,msg,'tool_calls') and not score(m,'tool',expected,
         dict(msg,content='Tomorrow will be sunny.'),'tool_calls'),'mixed forecast accepted')
    FAILED.append('diagnostic-invented-content')
    flags=options(folder,'Q08',count=10,blocks=5)
    slots={i:(i,c,s) for i,c,s in selections('Q08',5,'stock')}
    flags.overlay=slots[0][2]['arm']=='overlay'
    require(len(remaining(flags,slots,{}))==1,'cross-weight launch selected')
    flags.overlay=not flags.overlay
    denied('noncontiguous-Q08',lambda:remaining(flags,slots,{}))
    flags.start=1
    denied('skip-first-Q08',lambda:remaining(flags,slots,{}))
    flags.start=0
    flags.task_id=slots[4][1].id
    denied('filter-first-Q08',lambda:remaining(flags,slots,{}))


def trajectory(path, rows, *, faster):
    """Construct a deterministic in-memory clock test, with no report or lease output."""
    proofs=[strict_json(line) for line in (path/'measurements.jsonl').read_bytes().splitlines()]
    adjusted=deepcopy(rows)
    least=min(t['tokenizer_cpu_ns'] for r in rows for t in r['turns'])
    require(least>=100 and {r['arm'] for r in rows}=={'full','cache'},'incorrect timing fixture')
    for row,proof in zip(adjusted,proofs,strict=True):
        elapsed=least*95//100 if faster and row['arm']=='cache' else least
        for sample,turn in zip(proof['renderer'],row['turns'],strict=True):
            removed=sample['tokenizer_cpu_ns']-elapsed
            sample['phases'][-1]-=removed
            sample['cpu1']-=removed
            turn['tokenizer_cpu_ns']=sample['tokenizer_cpu_ns']=elapsed
    content=b'\n'.join(canonical(p) for p in proofs)
    measurements.retained(SimpleNamespace(read_bytes=lambda:content),adjusted)
    return adjusted


def admission(a,identity,slots,rows,pair):
    """Test result/authorize using isolated, in-memory admission of already regraded fixtures."""
    data={r['ordinal']:r for r in rows}
    timing=pair['tokenizer_speedup']
    expected=timing['median']>=1.01 and timing['ci95'][0]>1
    legs=list(data)
    trial=deepcopy(a)
    trial.resume=[a.out]
    confirmation=deepcopy(a)
    confirmation.split='confirmation'
    confirmation.pilot_runs=[a.out]
    named=dict(identity,split='confirmation')
    split=False
    version=1

    def fixture(opts,pins,offline=False,regrade=False):
        require(opts.split=='pilot' and opts.resume==[a.out] and regrade and not offline,
                'unexpected call into isolated fixture admission')
        # A foreign trace, route or pilot binding must also fail the unmodified
        # receipt reader. Never mock its authentication or production policy.
        if canonical(pins)!=canonical(identity):
            prior(a.out,pins,slots,offline=True)
            raise AssertionError('foreign identity did not stop at prior')
        pieces=[legs[:1],legs[1:]] if split else [legs]
        inputs=[dict(path='synthetic-in-memory',live_sha256=digest(['synthetic',version]),
                     status='COLLECTED',seconds=sum(data[i]['end_to_end_s'] for i in ids)+1,
                     started_epoch_ns=j*10**9+1,final_epoch_ns=(j+1)*10**9-1,
                     job='authored-'+str(j),created=j,drained=j+1,ordinals=ids)
                for j,ids in enumerate(pieces)]
        return slots,data,inputs
    with patch.object(collect,'gather',fixture):
        pilot=collect.result(trial,identity)
        require(pilot['eligible_for_confirmation'] is expected and pilot['intact_brackets']
                and pilot['regraded']==900,'inconsistent five-block gate')
        if expected:
            result=collect.authorize(confirmation,named)
            require(result==dict(named,pilot_result=digest(pilot),pilot_jobs=['authored-0'],
                                 pilot_drained=1,pilot_final_epoch_ns=10**9-1),'unbound pilot digest or lease chronology')
            version+=1
            changed=collect.authorize(confirmation,named)
            require(changed!=result,'pilot mutation did not change confirmation identity')
            denied('wrong-pilot',lambda:prior(a.out,dict(identity,pilot_result=result['pilot_result']),
                                              slots,offline=True))
        else:
            denied('unqualified-finalist',lambda:collect.authorize(confirmation,named))
        # A trusted positive and a null timing trajectory both pass the same
        # frozen summarizer. Keep the synthetic samples strictly in memory.
        data={r['ordinal']:r for r in trajectory(a.out,rows,faster=True)}
        positive=collect.result(trial,identity)
        fixed=collect.authorize(confirmation,named)
        later=dict(job='later',created=1,started_epoch_ns=10**9+1)
        collect.distinct_leases(fixed,[later])
        denied('pilot-job-reused',lambda:collect.distinct_leases(fixed,[dict(later,job='authored-0')]))
        denied('confirmation-too-early',lambda:collect.distinct_leases(fixed,[dict(later,created=0)]))
        denied('same-second-reversal',lambda:collect.distinct_leases(fixed,[dict(later,started_epoch_ns=10**9-2)]))
        denied('duplicate-live-lease',lambda:collect.distinct_leases(identity,
               [dict(job='duplicate',ordinals=[i]) for i in (0,1)]))
        denied('overlapping-lease-epochs',lambda:collect.distinct_leases(identity,
                   [dict(job='one',drained=1,final_epoch_ns=10**9+2),later]))
        version+=1
        require(fixed!=collect.authorize(confirmation,named),'isolated pilot identity unchanged')
        data={r['ordinal']:r for r in trajectory(a.out,rows,faster=False)}
        denied('zero-bound-digest',lambda:collect.authorize(confirmation,named))
        data={r['ordinal']:r for r in trajectory(a.out,rows,faster=True)}
        denied('wrong-route',lambda:collect.authorize(confirmation,dict(named,route='router')))
        denied('wrong-trace',lambda:collect.authorize(confirmation,dict(named,trace=2)))
        split=True
        denied('split-bracket',lambda:collect.authorize(confirmation,named))
    require(collect.prior is prior,'fixture escaped admission test')
    return ('positive-digest-control' if expected else 'observed-control-below-threshold'),positive['paired']


def finalist(dest):
    # Exercise all 900 synthetic executable legs, including SQL and closed
    # tool actions, then independently reconstruct and regrade their native IDs.
    experiment='T04'
    a=options(dest,experiment,count=900,blocks=5)
    rows,identity,slots=execute(a)
    require(len(slots)==len(rows)==900 and all(r['solved'] for r in rows)
            and sum(r['passed'] for r in rows)==408*15 and sum(r['calls'] for r in rows)==24*15,
            'incomplete authored five-block controls')
    denied('fixture-to-live',lambda:prior(dest,identity,slots,False,Replay(BUILD/'tokenizer.json')))
    checks=list(parity(rows))
    require(checks and all(x['diagnostic_match'] for x in checks),'unexpected T04 drift')
    pair=paired.summarize(rows,'pilot',experiment,False,5)
    end=scoring.compare(rows,experiment,'pilot',5)
    require(all(end[k]['bootstrap_draws']==10000 for k in ('all','coding','tool')) and
            pair['prompt_parity'] and not pair['promotion'],'missing bootstrap or prompt equality')
    observed,pair=admission(a,identity,slots,rows,pair)
    # Do not let machine-dependent fixture CPU speed determine a test outcome.
    # This positive threshold control is wholly in RAM and cannot authorize
    # confirmation inference or be passed to any live command.
    eligibility=dict(comparison=experiment,split='pilot',blocks=5,cold=False,missing=[],drift=[],
       count=900,regraded=900,ordered_inputs=True,parity_checks=len(checks),statuses={'solved':900},
       input_collections=[{'status':'COLLECTED'}],intact_brackets=True,paired=pair,paired_end_to_end=end)
    require(scoring.pilot_eligible(eligibility),'positive in-memory threshold control failed')
    for key,v in (('missing',[33]),('drift',[34]),('ordered_inputs',False),('regraded',899),
              ('parity_checks',0),('intact_brackets',False),('blocks',3),('cold',True),
              ('input_collections',[dict(status='HOLD_STATE')]),('statuses',dict(timeout=1)),
              ('statuses',dict(transport=1)),('paired',dict(pair,tokenizer_speedup=dict(median=1.04,ci95=[1,1.05])))):
        require(not scoring.pilot_eligible(dict(eligibility,**{key:v})),'finalist guard failed '+key)
        FAILED.append('finalist-'+key+('-transport' if isinstance(v,dict) and 'transport' in v else ''))
    return dict(authored_legs=len(rows),admission_control=observed,grader_checks=sum(r['passed'] for r in rows),
                tool_actions=sum(r['calls'] for r in rows),parity_checks=len(checks),bootstrap_draws=10000)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--accounting',type=Path,required=True)
    parser.add_argument('--five-block',action='store_true')
    a=parser.parse_args()
    require(all(p.resolve().is_relative_to((BUCKET/'tools').resolve()) for p in (a.out,a.accounting)),
            'use the private CPU testing directory')
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    proof=lease()
    admission_cost(a.out/'cutoff')
    controls(a.accounting)
    complete=finalist(a.out/'fixture-T04') if a.five_block else None
    summary=dict(scope='CPU FAULT INJECTION AND AUTHORED TESTS ONLY',status='PASS',
                 archive_replayed=proof,five_block=complete,negative_cases=FAILED,
                 rejected=len(FAILED),new_model_measurements=0,confirmation_requests=0,promotion=False)
    write(a.out/'fixture.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':
    main()
