#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Authenticate unstaged packs and challenge retained readers with synthetic in-memory channels."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from check_quality import BUCKET, Memory, canonical, identities, launch_sources, live, options, require
from check_quality import sha, strict_json, trusted_lease, write
import common

ADAPTER='fb25f511e821be307d4d2616fb5333f8810968aec1eb9184001d7c594a729f19'
SERVER='1dcfc80be3db0e0c8262dc251c6fb0e897921c22cef4107eb02508134f7b3856'
OFFLINE={
    'raw7paired':('e87958e59cc0ed527e4507eb914f8e1c968a391b9a776a01c0f20370ab0d2bf7',
             '3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046',
             '3d9067f1d888b1ec9b52fef8ec2ca92b6f7d5dc5306caee9412041bc5b3d79cd',
             'tools/boot1511/num3-a/cancel',True),
    'raw6paired':('33a994aa1301012249f5ae65c1efca5c43a785c6622e52cf68905bcd0eedfea1',
             '359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             '4bc7a8493b15c69da373de9574e4175e8205f0b19f2437fb40358a09cc2002d0',
             'tools/boot1511/num3-a/baseline',False),
    'raw7num':('6133ae28d11032ece59d8726d3b24adb154ca7066cb4c140b4191bbd2768125d',
             '3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046',
             '04bc3660b2dd14d12e66b3f8b5b5e347de3f7883a991fd30ed608f697ea41c2b',
             'tools/boot1511/num1-a/cancel',True),
    'raw6num':('05698e2d99e4f63a0f6e7e67b36e9058d3fcf4f900c42131d33afd1b03b91d78',
             '359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             'b407b483f0842363caef64b33545bc43b25118e2a3ba202a4bca86e769b251bd',
             'tools/boot1511/num1-a/baseline',False),
    'raw7split':('2f7a9017b5b26dfb117b6d9707e6b701917a676feb23c6610f8140c189f62346',
             '3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046',
             '96235b4b48b0c8efeae584d59d5ebf44d7d7cfed20b6350cee6175655513f628',
             'raw/boot1511/channels3-a/cancel',True),
    'raw6l':('75a1b4fbe87a56dbaa7023ac9aecbb6c75ec55194ebe943b6bb817a9f3634f74',
             '359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             'ae8a73623b90ededa18c2626b52243bfeb806c6d241891ea72b33bc434ca9456',
             'live6l-readonly',False),
    'raw6k':('1b549b9ef1877014a855568728276865d6fba61fcadf7521ca8116de3e54bd0c',
             '359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             'b4444cdffbf0aebf612ae749e378421fa2460061fd4ba6a81c73e0fb73cc23c3',
             'live6k-readonly',False),
    'raw7':('e2b64913521430f286501386b6aa31747745b330ab6db526705e2e84219bfd74',
            '3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046',
            'b066ea2681bea92a9422790294bdc3cc8cbce632253101a7e4ce57b8010633b8',
            'raw/boot1511/channels2-a/cancel',True),
}


def manifest(path,pin,excluded):
    require(sha(path)==pin,'wrong sealed manifest')
    root=path.parent
    files=list(root.rglob('*'))
    require(all(not p.is_symlink() and (p.is_dir() or p.is_file()) and p.stat().st_mode&0o222==0
                for p in (root,*files)),'pack must be immutable and self-contained')
    expected={str(f.relative_to(root)) for f in files if f.is_file()}-{path.name,*excluded}
    seen=set()
    for line in path.read_text().splitlines():
        m=re.fullmatch(r'([a-f0-9]{64})  (\S+)',line)
        require(m and m[2] in expected-seen and sha(root/m[2])==m[1],'altered or duplicate pack file')
        seen.add(m[2])
    require(seen==expected,'unbound pack files')
    return len(seen)


def channel(job,name,text):
    raw=text.encode()
    return f'HY41 channel {job} {name} {len(raw)} {sha256(raw).hexdigest()}\n'+text


def exercise(tag,pack,pin,*,overlay=False):
    # Reuse the pre-channel observer samples strictly in memory. All rewritten
    # receipts, clocks and pulses are synthetic and never persist as live data.
    archive=pack['archive']
    build=archive/'build/engines/hy41'
    source=BUCKET/'afterpower1'
    files=Memory(source)
    sample=strict_json((source/'live.json').read_bytes())
    require(sample['stage']=='postboot' and sample['status']=='OBSERVATION_ONLY'
            and sample['server_sha256']==sha(source/'server.log'),'wrong historical input')
    repaired=pin==common.Q08_NUM
    require(not overlay or repaired,'only Q08 controls may request an overlay fixture')
    a=(options(source,'Q08',pin=pin,overlay=overlay,blocks=1,quality_only=True)
       if repaired else options(source,pin=pin))
    identity=identities(build,archive/'assets.json',a)
    plan,ready,job=[strict_json(files.items[n+'.json']) for n in ('plan','ready','job')]
    lines=files.items['server.log'].decode().splitlines(True)
    rows=''.join(x for x in lines if x.startswith('HY41 hardware '))
    peak,=[x for x in lines if x.startswith('peak HBM, junction')]
    final,=[x for x in lines if x.startswith('HY41 final ')]
    first=round(sample['attempts'][0]['start']*1e9)
    last=round((sample['attempts'][0]['start']+sample['attempts'][0]['wall'])*1e9)
    start=first-round(sample['ready_seconds']*1e9)-1_000_000
    begun=first-1_000_000
    launch=dict(sample['launch'],host=pack['host'],channels=1)
    if repaired:
        cli=launch['command']
        cli[cli.index('--model')+1]=strict_json((archive/'assets.json').read_bytes())['model']
        ready['health']['overlay_sha256']=common.Q08_PAYLOAD if overlay else None
    if overlay:
        ready['health']['weights']='uncensored'
        sample['stock']=plan['stock']=False
        plan['command'].remove('--stock')
        launch['command'].remove('--stock')
        lines=[s.replace('stock weights','uncensored weights') for s in lines]
    delta=round(launch['initial']['epoch']*1e9)-launch['initial']['monotonic_ns']
    begin=dict(client_started_s=start/1e9,client_started_ns=start,client_started_epoch_ns=start+delta)
    timing=dict(**begin,submitted_ns=start+1_000_000,ready_ns=begun,ready_epoch_ns=begun+delta,
                ready_seconds=(begun-start)/1e9,
                health_observed_ns=ready['health']['temperature'][4]+1_000_000)
    ready.update(launch=launch,clock=timing)
    plan['command'][2],job['max_sec']='900',900
    c=SimpleNamespace(a=SimpleNamespace(sources=launch_sources(archive)))
    hashes=live.attest.manifest(c,live.PROJECT,archive,live.HERE)
    setup=[start-1_000_000_000,start-900_000_000]
    plan.update(stage='protocol',pack=pin,weight_kind=common.weight_kind(pin,not overlay),cpu_setup_ns=setup,
               source_sha256=live.SOURCE_SHA,input_hashes={
        str(live.PACK/Path(k).relative_to(archive)) if Path(k).is_relative_to(archive) else k:v
        for k,v in hashes.items()},**begin)
    files.items.update({'plan.json':canonical(plan),'job.json':canonical(job),'ready.json':canonical(ready)})
    temp=ready['health']['temperature']
    samples=[[*temp[:4],temp[4]-i*200_000_000] for i in reversed(range(13))]
    samples.append([*sample['peaks'],0,temp[4]+50_000_000])
    while samples[-1][4]<=last:
        samples.append([*temp[:4],samples[-1][4]+100_000_000])
    pulses=''.join(f'HY41PULSE {i} {t} {t+1} {h} {j} {v} {state}\n'
                   for i,(h,j,v,state,t) in enumerate(samples))
    mark=samples[0][4]
    child=f'HY41CHILD 0 {mark} {mark+2} {mark+3} 20001\n'
    pulses=pulses.replace('\n','\n'+child,1)
    guard=sha(build/'guarded.py')
    split=guard in live.attest.SPLIT_GUARDS
    content=''
    if split:
        # Replay the complete child manifest only. None of the recorded native
        # work, supervisor clocks or temperatures belong to this CPU fixture.
        original=(BUCKET/'dfly6k1/server.log').read_bytes()
        marker,=[m for m in live.attest.CHANNEL.finditer(original) if m[2]==b'stderr']
        body=original[marker.end():marker.end()+int(marker[3])]
        require(sha256(body).hexdigest()==marker[4].decode(),'source observer hash')
        module_lines=[s.decode() for s in body.splitlines(True) if s.startswith(b'[vegajet::kfd] ')]
        require(len(module_lines)==593 and sum(' hsaco manifest ok: ' in s for s in module_lines)==591,
                'different historical KFD channel')
        content=''.join(module_lines)
        if overlay:
            on,done=live.attest.OVERLAYS['q08-full']
            content=on.decode()+'\n'+content+done.decode()+'\n'
        lines=[s for s in lines if '[vegajet::kfd]' not in s and not s.startswith('watcher trip ')]
        pulses='watcher trip 133 local stop 126\n'+pulses
    def native(body):
        return f'HY41NATIVE {len(body.encode())} {sha256(body.encode()).hexdigest()}\n'+body
    tail=native(content) if split else ''
    peak+=tail
    head=''.join(('HY41 live '+canonical(launch).decode()+'\n' if line.startswith('HY41 live ') else line)
                 for line in lines if not line.startswith(('HY41 hardware ','peak HBM, junction','HY41 final ')))
    text=head+channel(job['id'],'hardware',rows)+channel(job['id'],'stderr',pulses+peak)+final
    files.items['server.log']=text.encode()
    finish=max(strict_json(final.removeprefix('HY41 final '))['monotonic_ns']+1_000_000,
               job['changed']*10**9-delta+1)
    sample.update(pack=pin,stage='protocol',weight_kind=common.weight_kind(pin,not overlay),cpu_setup_ns=setup,
                  source_sha256=live.SOURCE_SHA,command=plan['command'],
                  input_hashes=plan['input_hashes'],ledger_row=job,launch=launch,**timing,
                  ready_temperature=temp,ready_monotonic_ns=temp[4],
                  frozen=identity['manifest'],comparison=a.experiment,route='direct',split='pilot',
                  guard_sha256=guard,collection_interval_ns=[first,last],attempts=[],
                  final_ns=finish,wall=(finish-start)/1e9)
    live.attest.telemetry(sample,text)
    def inspect(f,rep):
        hashes={k:sha(f/k) for k in rep['evidence_sha256']}
        rep.update(evidence_sha256=hashes,server_sha256=hashes['server.log'],
                   receipt_sha256={k:hashes[k] for k in rep['receipt_sha256']})
        return trusted_lease(f,rep,identity,['turn-000.json'])
    require(inspect(files,deepcopy(sample))==int(plan['command'][6]),'wrong synthetic service identity')
    delayed=deepcopy(ready)
    delayed['health']['temperature']=samples[2]
    seen=samples[2][4]+1000
    delayed['clock']['health_observed_ns']=seen
    late=deepcopy(files)
    late.items['ready.json']=canonical(delayed)
    rep=dict(sample,health_observed_ns=seen,ready_monotonic_ns=samples[2][4],ready_temperature=samples[2])
    require(begun-seen>2_000_000_000 and inspect(late,rep)==int(plan['command'][6]),
            'models response duration mistaken for health freshness')
    rejected=[]
    child_faults=('child-byte-count','child-payload','child-kfd','child-mixed','child-injected',
                  'child-stripped','child-receipt','child-duplicate','partial-kfd','doubled-kfd',
                  'missing-watcher','different-watcher') if split else ('extra-diagnostics',)
    alternatives=('missing-weight-sha','other-weight-sha','wrong-overlay-reader') if repaired else ()
    for name in ('shift-start','shift-ledger','short-window','channel-size','channel-order','channel-marker',
                 'extra-clock','move-ready','different-channel','corrupt-pulse','wrong-launch',
                 'late-prequeue','hot-prequeue','paused-prequeue','warm-start','early-peak',
                 'stale-prequeue','stale-ready','bad-status','bad-model','waiting','short-context',
                 'missing-child','early-child','late-child','duplicate-child','wrong-child',
                 'missing-child-sample','wait-policy','wall','end-clock','publication',
                 'stale-submission','unmanaged','late-submit','premature-submit','missing-submit',
                 'wrong-request','claimed-ownership','bool-card','module-proof','mislabelled','unbound-arm',
                 'plan-missing-label','plan-other-label','plan-historical-label',
                 'setup-late','setup-bool','setup-plan','setup-reversed','setup-missing',
                 *alternatives,*child_faults):
        f,r=deepcopy(files),deepcopy(sample)
        if name.startswith('setup-'):
            obj=deepcopy(plan)
            if name=='setup-missing':
                del obj['cpu_setup_ns'],r['cpu_setup_ns']
            elif name=='setup-plan':
                obj['cpu_setup_ns'][0]+=200
            else:
                marker={'setup-late':[setup[0],start],
                        'setup-bool':[True,setup[1]],'setup-reversed':list(reversed(setup))}[name]
                obj['cpu_setup_ns']=r['cpu_setup_ns']=marker
            f.items['plan.json']=canonical(obj)
        if name.startswith('plan-'):
            obj=deepcopy(plan)
            if name=='plan-missing-label':
                del obj['weight_kind']
            elif name=='plan-other-label':
                obj['weight_kind']='stock' if overlay else 'q08-full'
            elif name=='plan-historical-label':
                obj['weight_kind']='hybrid-first-plane'
            else:
                raise AssertionError(name)
            f.items['plan.json']=canonical(obj)
        if name=='mislabelled':r['weight_kind']='stock' if overlay else 'q08-full'
        if name=='unbound-arm':del r['weight_kind']
        if name in ('missing-weight-sha','other-weight-sha'):
            obj=deepcopy(ready)
            if name=='missing-weight-sha':
                del obj['health']['overlay_sha256']
            else:
                obj['health']['overlay_sha256']=None if overlay else common.Q08_PAYLOAD
            f.items['ready.json']=canonical(obj)
        if name=='wrong-overlay-reader':
            on,done=live.attest.OVERLAYS['hybrid-first-plane']
            replace=on.decode()+'\n'+''.join(module_lines)+done.decode()+'\n'
            stderr=pulses+peak.removesuffix(tail)+native(replace)
            f.items['server.log']=(head+channel(job['id'],'hardware',rows)+
                                   channel(job['id'],'stderr',stderr)+final).encode()
        if name=='module-proof':
            r['loaded_modules']=dict(per_rank=0,base='0'*64,d02=True)
        if name=='extra-diagnostics':
            r['child_diagnostics']=dict(bytes=1,sha256='a'*64)
        if name=='child-receipt':
            r['child_diagnostics']['bytes']+=1
        if name in child_faults and split and name!='child-receipt':
            altered=dict(zip(child_faults,(tail.replace('HY41NATIVE ','HY41NATIVE 9'),
                tail.replace('manifest','manifEst',1),native('truncated\n'),content+tail,
                native(content+'HY41PULSE 123\n'),'',tail,tail*2,native(''.join(module_lines[:-1])),
                native(''.join(module_lines[:-1]+[module_lines[-2]])),tail,tail),strict=True))[name]
            stderr=pulses+peak.removesuffix(tail)+altered
            if name=='missing-watcher':
                stderr=stderr.split('\n',1)[1]
            if name=='different-watcher':
                stderr=stderr.replace('local stop 126','local stop 127',1)
            f.items['server.log']=(head+channel(job['id'],'hardware',rows)+
                                   channel(job['id'],'stderr',stderr)+final).encode()
        if name in ('unmanaged','wrong-request','claimed-ownership','bool-card'):
            obj=strict_json(f.items['prequeue.json'])
            if name=='unmanaged': obj['mode']='unmanaged'
            if name=='wrong-request': obj['requested']=[0,1]
            if name=='bool-card': obj['queue_clear_cards']=[False,1,2]
            if name=='claimed-ownership': obj['grants_ownership']=True
            f.items['prequeue.json']=canonical(obj)
        if name in ('late-submit','premature-submit','missing-submit','stale-submission'):
            obj=deepcopy(ready)
            if name=='missing-submit':
                del obj['clock']['submitted_ns'],r['submitted_ns']
            else:
                stamp=launch['initial']['monotonic_ns']+1 if name=='late-submit' else start-1
                if name=='stale-submission':
                    stamp=start+550_000_000
                    f.items['ready.frame']=f'50 55 113 0 {stamp-750000001}\n'.encode()
                obj['clock']['submitted_ns']=r['submitted_ns']=stamp
            f.items['ready.json']=canonical(obj)
        if name=='shift-start':
            fake=launch['initial']['monotonic_ns']
            changed=dict(client_started_s=fake/1e9,client_started_ns=fake,client_started_epoch_ns=fake+delta)
            f.items['plan.json']=canonical(dict(plan,**changed))
            r.update(**changed,ready_seconds=(begun-fake)/1e9)
        if name=='stale-prequeue':
            f.items['ready.frame']=f'50 55 113 0 {start-60_000_000_000}\n'.encode()
        if name=='stale-ready':
            obj=deepcopy(ready)
            obj['health']['temperature']=samples[2]
            r.update(ready_temperature=samples[2],ready_monotonic_ns=samples[2][4])
            f.items['ready.json']=canonical(obj)
        if name in ('bad-status','bad-model','waiting','short-context'):
            obj=deepcopy(ready)
            if name=='bad-status':
                obj['health']['status']='inactive'
            if name=='bad-model':
                obj['health']['model']='other'
            if name=='waiting':
                obj['health']['waiting']=1
            if name=='short-context':
                obj['models']['data'][0]['max_model_len']=131072
            f.items['ready.json']=canonical(obj)
        if name in ('missing-child','early-child','late-child','duplicate-child','publication'):
            fake=child
            if name=='missing-child':
                fake=''
            if name=='early-child':
                fake=child.replace(str(mark+2),str(mark))
            if name=='late-child':
                fake=child.replace(str(mark+3),str(mark+500_000_001))
            if name=='duplicate-child':
                fake+=child
            altered=pulses.replace(child,fake)
            if name=='publication':
                altered=altered.replace(f' {temp[4]+1} ',f' {temp[4]+2_000_000} ')
            f.items['server.log']=(head+channel(job['id'],'hardware',rows)+
                                   channel(job['id'],'stderr',altered+peak)+final).encode()
        if name=='wrong-child':
            r['child_launch']['pid']+=1
        if name=='missing-child-sample':
            obj=deepcopy(ready)
            obj['health']['temperature']=samples[0]
            obj['clock']['health_observed_ns']=mark+4
            f.items['ready.json']=canonical(obj)
            r.update(ready_temperature=samples[0],ready_monotonic_ns=mark,health_observed_ns=mark+4)
        if name=='wall':
            r['wall']+=3600
        if name=='end-clock':
            r['final_ns']+=1
        if name=='wait-policy':
            r['ledger_row']=dict(job,wait=300)
            f.items['job.json']=canonical(r['ledger_row'])
        if name=='shift-ledger':
            r['ledger_row']=dict(job,created=job['created']-120,changed=job['changed']-120)
            f.items['job.json']=canonical(r['ledger_row'])
        if name=='short-window':
            r['collection_interval_ns']=[last,first]
        if name=='channel-size':
            f.items['server.log']=text.replace(rows,rows[:-1],1).encode()
        if name=='channel-order':
            f.items['server.log']=(head+channel(job['id'],'stderr',pulses+peak)+
                                   channel(job['id'],'hardware',rows)+final).encode()
        if name=='channel-marker':
            injected='ROWS entry extra\n'+pulses+peak
            f.items['server.log']=(head+channel(job['id'],'hardware',rows)+
                                   channel(job['id'],'stderr',injected)+final).encode()
        if name=='extra-clock':
            f.items['ready.json']=canonical(dict(ready,clock=dict(timing,extra=1)))
        if name=='move-ready':
            r['ready_ns']+=1
        if name=='different-channel':
            r['observer_channels']['hardware']['bytes']-=1
        if name=='corrupt-pulse':
            fake=pulses.replace(f' {temp[4]+1} {temp[0]} ',f' {temp[4]+1} {temp[0]-1} ')
            f.items['server.log']=(head+channel(job['id'],'hardware',rows)+
                                   channel(job['id'],'stderr',fake+peak)+final).encode()
        if name=='wrong-launch':
            r['launch']['host']='0'*64
        if name=='late-prequeue':
            f.items['ready.frame']=f'50 55 113 0 {start}\n'.encode()
        if name=='hot-prequeue':
            f.items['ready.frame']=f'50 55 117 0 {start-1}\n'.encode()
        if name=='paused-prequeue':
            f.items['ready.frame']=f'50 55 113 1 {start-1}\n'.encode()
        if name=='warm-start':
            current=deepcopy(ready)
            current['health']['temperature'][0]=57
            f.items['ready.json']=canonical(current)
            r['ready_temperature']=current['health']['temperature']
            r['peaks'][0]=57
            fake=pulses.replace(f' {temp[0]} {temp[1]} ',f' 57 {temp[1]} ')
            peak2='peak HBM, junction, VrMem1 raw '+json.dumps(r['peaks'])+'\n'+tail
            f.items['server.log']=(head+channel(job['id'],'hardware',rows)+
                                   channel(job['id'],'stderr',fake+peak2)+final).encode()
        if name=='early-peak':
            f.items['server.log']=(head+channel(job['id'],'hardware',rows)+
                                   channel(job['id'],'stderr',peak.removesuffix(tail)+pulses+tail)+final).encode()
        try:
            inspect(f,r)
        except (ValueError,RuntimeError) as error:
            if name.startswith('plan-'):
                require('contradictory loaded weights' in str(error),'failed unintended classification gate')
            if name.startswith('setup-'):
                require('CPU setup interval' in str(error),'failed unintended setup gate')
            if name in ('late-prequeue','hot-prequeue','paused-prequeue'):
                require('prequeue admission' in str(error),'failed unintended prequeue gate')
            if name=='early-peak':
                expected='child stderr mixed into supervisor stream' if split else 'peak before final pulse'
                require(expected in str(error),'failed unintended peak gate')
            if name=='warm-start':
                require('supervisor startup pulse' in str(error),'failed unintended startup gate')
            rejected.append(name)
        else:
            raise AssertionError('accepted channel fault '+name)
    return dict(tag=tag,pack_sha256=pin,host_sha256=pack['host'],runtime_sha256=pack['runtime'],
                marked_prefill=identity['marked_prefill'],source_count=len(hashes),rejected=rejected)


def check(tag):
    pin,host,runtime,name,marked=OFFLINE[tag]
    archive=BUCKET/name
    require(archive.resolve()!=live.PACK.resolve(),'only archival snapshots are eligible')
    build=archive/'build/engines/hy41'
    n=manifest(archive/'live.sha256',pin,[])
    m=manifest(build/'runtime.sha256',runtime,['BUILT'])
    require(sha(archive/'server.py')==SERVER and sha(build/'guarded.py') in live.attest.TIMED_GUARDS
            and sha(common.HY/'hy41_serve.py')==ADAPTER,'supervisor or reader mismatch')
    pack=dict(host=host,runtime=runtime,assets=common.ASSETS,archive=archive,
              marked_prefill=marked,adapter=ADAPTER)
    require(common.reviewed(pin)==pack,'registered pack differs from independent control')
    common.checked(pin,archive,marked=marked,archived=True)
    row=exercise(tag,pack,pin)
    row.update(files=n,runtime_files=m)
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--out',required=True,type=Path)
    a=parser.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()),'private CPU evidence required')
    rows=[check(tag) for tag in OFFLINE]
    result=dict(scope='CPU ONLY. Synthetic channel replay on immutable candidate packs',
                status='PASS',device_access=False,live_launch=False,model_measurements=0,
                promotion=False,packs=rows,rejected=sum(len(row['rejected']) for row in rows))
    write(a.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!='packs'}))
