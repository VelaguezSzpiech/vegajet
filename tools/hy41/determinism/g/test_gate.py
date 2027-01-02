#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""In-memory Client with temporary, synthetic-only evidence, never sent or persisted."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

from test_driver import Client
import driver
from turns import prepare
from canary import sha
from compare import require
from gate import attest, bound_report, gate, health, live, manifest, obj, paired, provenance, sealed, transcript, PAIRED_PACK
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'reading'))
import channel_fixture as channels


def save(p,value):
    p.write_text(json.dumps(value)+'\n')


def frame(t):
    err={k:dict(ce=0,ue=0) for k in ('umc','mmhub','gfx','sdma')}
    err['umc']['de']=0
    uids=['a000000000000001','a000000000000002','a000000000000003']
    return dict(monotonic_ns=t,epoch=1700000000+t/1e9,
                cards=[dict(uid=k,watts=200,mem_mC=44000,junction_mC=50000,
                            sclk=1200,mclk=1000,errors=err) for k in uids])


def fixture(job,project,build,section,index,pin,reverse=False,*,first_ns=None):
    job.mkdir(mode=0o700)
    context=262144
    pack=sealed(build,pin)
    seq=prepare(project,build,section,reverse=reverse)
    client=Client(job,seq,True,None,build)
    with patch.object(driver,'prepare',return_value=seq),redirect_stdout(StringIO()):
        driver.run_turns(client,project,build,section,reverse=reverse)
    r=client.report
    stamp=r['attempts'][0]['temperature'][4]
    first=stamp-1_000_000 if first_ns is None else first_ns
    require(first<stamp,'fixture start must precede READY')
    last=time.monotonic_ns()
    ident=f'{index:032x}'
    launch=dict(job=ident,host=sha(build/'hy41_flash'),initial=frame(first),
        command=['/usr/bin/python3','-IB',str(live.PACK/'vegajet-run'),'serve','hy41','--model',
                 json.loads((pack/'assets.json').read_text())['model'],'--port','4000',
                 '--ctx',str(context),'--stock','--trace-committed','2','--reset-far-padding',
                 '--session-mib','768','--session-slots','8'])
    raw=client.log.read_text()
    guard=sha(build/'guarded.py')
    isolated=b'HY41 channel ' in (pack/'server.py').read_bytes()
    base,clock,lease=channels.clock(first,stamp,last,timed=guard in attest.TIMED_GUARDS) if isolated else ({},{},{})
    peak=[55,65,117]
    if isolated:
        require(guard in (attest.PULSE_GUARD,*attest.TIMED_GUARDS),'incompatible G fixture')
        launch['channels']=1
    with client.log.open('w') as f:
        print('HY41 live '+json.dumps(launch),file=f)
        print(f'ready on http://127.0.0.1:4000, context {context}, stock weights',file=f)
        if not isolated:
            for ts in range(first+1,last,1_000_000_000):
                print('HY41 hardware '+json.dumps(frame(ts)),file=f)
        f.write(raw)
        print(f'HY41 shutdown {ident} requested\naddress check: 1 launches PASS',file=f)
        print('engine ended with 0',file=f)
        if isolated:
            f.write(channels.observer(ident,first,last,frame,peak,
                                     r['attempts'][0]['temperature'],r['attempts'],
                                     timed=guard in attest.TIMED_GUARDS,split=guard in attest.SPLIT_GUARDS))
        else:
            print('peak HBM, junction, VrMem1 raw',peak,file=f)
        print('HY41 final '+json.dumps(frame(last)),file=f)
    command=[str(live.PROJECT/'card.sh'),'live','300','30','--',str(live.PACK/'serve.sh'),'4000',str(context),
             '--stock','--reset-far-padding','--trace-committed','2','--g-replay']
    sources=manifest(pack)
    plan=dict(stage=section,command=command,pack=pin,stock=True,weight_kind='stock',trace=2,context=context,reset=True,
              input_hashes=sources,source_sha256=live.SOURCE_SHA,synthetic_fixture=True,**base)
    save(job/'plan.json',plan)
    ledger=dict(id=ident,uid=os.getuid(),mask=7,cards=[0,1,2],op='run',purpose='hy41-live',
                state='drained',max_sec=300,**lease)
    save(job/'job.json',ledger)
    save(job/'prequeue.json',dict(mode='managed',grants_ownership=False,result='preflight_passed',blocked_by=[],jobs=[],
                                  requested=[0,1,2],queue_clear_cards=[0,1,2]))
    save(job/'ready.json',dict(launch=launch,clock=clock,health=dict(context=context,active_slots=1,waiting=0,
        status='ok',weights='stock',model='hy4.1-flash',g_session_mib=768,g_session_slots=8,
        temperature=r['attempts'][0]['temperature']),models=dict(data=[dict(id='hy4.1-flash',
        context_length=context,max_model_len=context)])))
    (job/'ready.frame').write_text(f'50 55 113 0 {first-3_000_000}\n')
    evidence={p.name:sha(p) for p in job.iterdir()}
    r.update(**plan,job=ident,server_rc=0,launch=launch,drained=True,native_count=len(seq),
             server_sha256=sha(client.log),peaks=peak,status='COLLECTED',
             evidence_sha256=evidence,ledger_row=ledger,
             event_sha256={k:transcript.digest_trace(v) for k,v in client.frozen.items()},
             receipt_sha256={k:v for k,v in evidence.items() if k not in ('server.log','job.json')},
             guard_sha256=guard,ready_monotonic_ns=stamp,
             ready_temperature=r['attempts'][0]['temperature'],draft_sources=[],
             collection_interval_ns=[stamp,last])
    r.update(clock)
    if isolated:
        channels.finish(r,last)
    attest.telemetry(r,client.log.read_text())
    save(job/'live.json',r)
    return r


def rejects(fn,*args,reason=None,**kwargs):
    try:
        fn(*args,**kwargs)
    except ValueError as exc:
        if reason is not None:
            require(str(exc)==reason,'unexpected rejection: '+str(exc))
        return
    raise ValueError('invalid evidence accepted')


def main(project,build):
    pin=sha(build.parents[2]/'live.sha256')
    for bad in ('{"sclk":1200,"sclk":1300}', '{"n":[1e9999]}', '[NaN]', '[-Infinity]'):
        rejects(obj,bad)
    rejects(sealed,build,'f'*64)
    with tempfile.TemporaryDirectory(prefix='.synthetic-g-') as d:
        jobs=[Path(d)/'probe',Path(d)/'all',Path(d)/'reverse']
        for i,(job,stage) in enumerate(zip(jobs,('probe','all','all')),1):
            reverse=i==3
            report=fixture(job,project,build,stage,i,pin,reverse)
            args=[job,build,report,stage,262144,pin,reverse,False]
            provenance(*args)
            rejects(provenance,*args[:5],'f'*64,*args[6:])
            rejects(provenance,*args[:6],reverse,True)
            rejects(provenance,*args[:2],dict(report,drained=False),*args[3:])
            if i==1:
                if pin==PAIRED_PACK:
                    missing=deepcopy(report)
                    del missing['weight_kind']
                    rejects(provenance,*args[:2],missing,*args[3:],reason='wrong G weights receipt')
                    for kind in (None,False,'hybrid-first-plane','q08-full'):
                        rejects(provenance,*args[:2],dict(report,weight_kind=kind),*args[3:],
                                reason='wrong G weights receipt')
                    path=job/'plan.json'
                    original=path.read_bytes()
                    try:
                        bad=deepcopy(report)
                        save(path,dict(obj(original),weight_kind='q08-full'))
                        for k in ('receipt_sha256','evidence_sha256'):
                            bad[k]['plan.json']=sha(path)
                        rejects(provenance,*args[:2],bad,*args[3:],reason='wrong G weights plan')
                    finally:
                        path.write_bytes(original)
                missing=deepcopy(report)
                del missing['collection_interval_ns']
                rejects(provenance,*args[:2],missing,*args[3:])
                stamp=report['ready_monotonic_ns']
                missing['collection_interval_ns']=[stamp,stamp+1]
                rejects(provenance,*args[:2],missing,*args[3:])
                if report['guard_sha256'] in attest.TIMED_GUARDS:
                    if report['guard_sha256'] in attest.SPLIT_GUARDS:
                        for selector in ('D02','D01_D02',None,''):
                            rejects(provenance,*args[:2],dict(report,selector=selector),*args[3:],
                                    reason='G base-only selector')
                        log=job/'server.log'
                        original=log.read_text()
                        bad=deepcopy(report)
                        try:
                            log.write_text(channels.extra_module(original,bad,attest))
                            save(job/'live.json',bad)
                            rejects(provenance,*args[:2],bad,*args[3:],reason='G base-only selector')
                            del bad['selector']
                            save(job/'live.json',bad)
                            rejects(provenance,*args[:2],bad,*args[3:],reason='G base-only registration')
                            bad['loaded_modules']=report['loaded_modules']
                            save(job/'live.json',bad)
                            rejects(provenance,*args[:2],bad,*args[3:])
                        finally:
                            log.write_text(original)
                            save(job/'live.json',report)
                        for k,v in (('observer_channels',{}),('child_diagnostics',{}),
                                    ('loaded_modules',dict(report['loaded_modules'],d02=0)),
                                    ('loaded_modules',dict(report['loaded_modules'],per_rank=196))):
                            rejects(provenance,*args[:2],dict(report,**{k:v}),*args[3:])
                    prior_queue=obj((job/'prequeue.json').read_text())
                    for key,v in (('mode','closed'),('grants_ownership',0),('blocked_by',['hold']),
                                  ('requested',[False,1,2]),('queue_clear_cards',[0,True,2])):
                        save(job/'prequeue.json',dict(prior_queue,**{key:v}))
                        fake=deepcopy(report)
                        h=sha(job/'prequeue.json')
                        fake['evidence_sha256']['prequeue.json']=fake['receipt_sha256']['prequeue.json']=h
                        rejects(provenance,*args[:2],fake,*args[3:],reason='mismatched fields '+key)
                    save(job/'prequeue.json',prior_queue)
                    for key,v in (('wall',0.0), ('health_observed_ns',stamp-1),
                                  ('submitted_ns',stamp),('final_ns',stamp), ('child_launch',{})):
                        rejects(provenance,*args[:2],dict(report,**{key:v}),*args[3:])
                    rejects(provenance,*args[:2],dict(report,final_ns=stamp,
                            wall=(stamp-report['client_started_ns'])/1e9),*args[3:])
            bad=deepcopy(report)
            first,next_turn=bad['attempts'][:2]
            first['wall']=next_turn['start']-first['start']+next_turn['wall']/2
            rejects(health,(job/'server.log').read_text(),bad,json.loads((job/'ready.json').read_text()),262144)
            rejects(paired,dict(report,pairs=[]),stage,reverse)
            rejects(paired,dict(report,attempts=report['attempts'][:-1]),stage,reverse)
        receipts=[sha(j/'live.json') for j in jobs]
        rejects(gate,project,build,jobs,'both-orders',pin)
        rejects(gate,project,build,jobs,'both-orders',pin,receipts=receipts)
        rejects(gate,project,build,jobs,'both-orders',pin,receipts=receipts[:-1],synthetic=True)
        rejects(gate,project,build,jobs,'both-orders',pin,receipts=receipts[::-1],synthetic=True)
        rejects(gate,project,build,jobs,'both-orders',pin,receipts=receipts[:1]*3,synthetic=True)
        result=gate(project,build,jobs,'both-orders',pin,receipts=receipts,synthetic=True)
        require(result['synthetic_fixture'] and result['result']=='SYNTHETIC_MATCH',
                'synthetic archive misrepresented')
        require([j['pair_count'] for j in result['jobs']]==[2,21,21] and
                len(result['audit']['pairs'])==52,'wrong sequence evidence')
        rejects(gate,project,build,jobs[::-1],'both-orders',pin,receipts=receipts[::-1],synthetic=True)
        prior=deepcopy(report)
        fake=dict(prior,g_boot_sha256='0'*64)
        save(job/'live.json',fake)
        rejects(bound_report,job,receipts[-1],True)
        changed=[*receipts[:-1],sha(job/'live.json')]
        rejects(gate,project,build,jobs,'both-orders',pin,receipts=changed,synthetic=True)
        fake=dict(prior,synthetic_fixture=False)
        save(job/'live.json',fake)
        boundary='synthetic evidence boundary'
        rejects(bound_report,job,sha(job/'live.json'),True,reason=boundary)
        save(job/'live.json',prior)
        require(sha(job/'live.json')==receipts[-1],'fixture rollback failed')
        original_plan=json.loads((job/'plan.json').read_text())
        save(job/'plan.json',dict(original_plan,synthetic_fixture=False))
        rejects(bound_report,job,receipts[-1],True,reason=boundary)
        save(job/'plan.json',original_plan)
        # Exercise the normal path predicate on private, synthetic-only files.
        with patch.object(live,'ROOT',Path(d)):
            prod=Path(d)/'cert-1229-1229'/'fixture'
            prod.mkdir(mode=0o700,parents=True)
            save(prod/'plan.json',original_plan)
            save(prod/'live.json',prior)
            rejects(bound_report,prod,receipts[-1],False,reason=boundary)
        # Both leases below have individually valid transcripts and distinct
        # receipts. Reject only the cross-job identity or chronology conflict.
        primary=bound_report(jobs[0],receipts[0],True)
        start,stop=provenance(jobs[0],build,primary,'probe',262144,pin,False,False)
        for index,begin,label,reason in (
                (1,None,'duplicate','different boot or reused lease'),
                (4,stop-1,'overlap','overlapping sessions or incorrect replay order')):
            extra=Path(d)/label
            row=fixture(extra,project,build,'all',index,pin,first_ns=begin)
            left,right=provenance(extra,build,row,'all',262144,pin,False,False)
            require((left>stop if begin is None else start<left<=stop<right),'test overlap setup')
            rejects(gate,project,build,[jobs[0],extra],'sequence',pin,
                    receipts=[receipts[0],sha(extra/'live.json')],synthetic=True,reason=reason)
        # Mutate a launch in the report, server, and ready file, then reconcile hashes.
        bad=deepcopy(report)
        old=deepcopy(bad['launch'])
        bad['launch']['command'][6]='unbound-model'
        ready=json.loads((job/'ready.json').read_text())
        ready['launch']=bad['launch']
        save(job/'ready.json',ready)
        bad['receipt_sha256']['ready.json']=bad['evidence_sha256']['ready.json']=sha(job/'ready.json')
        log=job/'server.log'
        original=log.read_text()
        log.write_text(original.replace(json.dumps(old),json.dumps(bad['launch'])))
        bad['server_sha256']=bad['evidence_sha256']['server.log']=sha(log)
        rejects(provenance,*args[:2],bad,*args[3:])
        ready['launch']=old
        save(job/'ready.json',ready)
        for changed in (original.replace('engine ended with 0','engine ended with 0\nengine ended with 0'),
                        original.replace('MEASURED COPY','REMOVED')):
            log.write_text(changed)
            report['server_sha256']=report['evidence_sha256']['server.log']=sha(log)
            save(job/'live.json',report)
            rejects(gate,project,build,[job],'reverse',pin,receipts=[sha(job/'live.json')],synthetic=True)
        log.write_text(original)
        report['server_sha256']=report['evidence_sha256']['server.log']=sha(log)
        provenance(*args)
        if 'client_started_ns' in report:
            (job/'ready.frame').write_text(f"50 55 113 0 {report['client_started_ns']+1}\n")
            report['receipt_sha256']['ready.frame']=report['evidence_sha256']['ready.frame']=sha(job/'ready.frame')
            rejects(provenance,*args)
        (job/'ready.frame').write_text('changed')
        report['receipt_sha256']['ready.frame']=report['evidence_sha256']['ready.frame']=sha(job/'ready.frame')
        rejects(provenance,*args)
    print('PASS CPU synthetic G gate, 3 matched jobs 58 turns 52 comparisons, 2 rejected leases, '
          '3 isolated synthetic-boundary negatives, seal, model, receipts, controls and lifecycle')


if __name__=='__main__':
    os.umask(0o077)
    main(*[Path(p).resolve() for p in sys.argv[1:]])
