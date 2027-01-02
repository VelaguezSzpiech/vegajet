#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Fail-closed replay gate for completed stock G probe and all-turn jobs.

This program never reads devices, launches a process or opens a service.
It verifies the requested scope only. The caller supplies the expected seal.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from audit import analyze, sha
from compare import require
from stage5 import HOST, verify
from turns import FORWARD, REVERSE
import attest
import live
import transcript
from drain import strict_json
from seal import WEIGHTS


HERE=Path(__file__).resolve().parent
RUNTIME='bc2ef29211937500670754c9789ea1d2d75f9cf0f62c3942851276c61773281a'
PULSE_RUNTIME='01108e44eb4d2c33c47a56e86854d3629e905e912c540adcb895d1c538f45079'
PULSE_HOST='e9430f7f760ddb4ed291ca742ebb87fc7ad431b3c4c29c64963f8b683c1907c8'
PULSE_PACK='90115e4f9f2744664e471e1ec1c16f5312ca0700c09826c7c9089867f9a02926'
TIMED_RUNTIME='fa815d44f783d080e3b26dfeb602de12a056e3811473359dcf9496b7e2b741bd'
TIMED_PACK='2c0f432738bed8d9415277d2cc9ffb945bd8eae28fc2ab7f978237e4802d82cf'
TIMED_GUARD='90393b72611897e59093a703a0a6ffbac1215770c7cf3d10a85cb7f127ce0299'
SPLIT_RUNTIME='5938e089cd5ed03eb5933fe51e75eb2a45b41ea2aac9b259cd1b161806e007c7'
SPLIT_PACK='6018d789e74ff4dc3542d934a45a8324bbaa5021d552a9cf6db12aa9b1e49f0b'
SPLIT_GUARD='bc3ca9b5bd623522b35c07eb82b2b74c0895cf77c0470fc9643ee2183537c3b9'
PAIRED_RUNTIME='5468355e40fd9f0dffd8d1a0f9b61d16c242cdae43b2e2d8c6c876fc5267f724'
OLD_PAIRED='17788cb2140d5aeb5c54245af08d0b8016133ca63e71a567f0dc65f4d9f21002'
PAIRED_PACK='450d8467ab654dab0cd4036dbc069bc71e92c27ac45000f172cf27c4d8a28fbe'
RAS_READER='6f13fdd91c986aa8096576080fc4bb3093b622a8daa35480f57327c28a294973'
PAIRED_GUARD='ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
BASE_ONLY=dict(base='e036f983a73e4b892e2aea9791804e903fc99fa47e5bef047869091ccce9a137',
               per_rank=197,d02=False)
ASSETS='a90fa360bef547964a5bc814b8f01cd33d00505ecb7950414d5e8f9bbdae716a'


def obj(text):
    return strict_json(text)


def load(p):
    require(p.is_file() and not p.is_symlink(),'missing or linked evidence '+p.name)
    return obj(p.read_text())


def exact(row,**expected):
    require(type(row) is dict,'missing typed fields')
    different=[k for k,v in expected.items() if k not in row or not transcript.same(row[k],v)]
    require(not different,'mismatched fields '+', '.join(different))


def sealed(build,pin):
    """Derive trust from an independently retained pack pin, before any adapter import."""
    pack=build.parents[2]
    require(build==pack/'build/engines/hy41' and pack.resolve()==pack and
            pack.stat().st_uid==os.getuid() and pack.stat().st_mode&0o077==0,
            'expected a private, unlinked campaign package')
    manifest=pack/'live.sha256'
    require(not manifest.is_symlink() and manifest.is_file() and sha(manifest)==pin,
            'supplied package and pinned manifest differ')
    paths={}
    for line in manifest.read_text().splitlines():
        digest,name=line.split('  ',1)
        p=pack/name
        require(re.fullmatch('[a-f0-9]{64}',digest) and name not in paths and
                not Path(name).is_absolute() and '..' not in Path(name).parts and
                Path(name).as_posix()==name and p.resolve()==p and p.is_file() and
                sha(p)==digest,'invalid sealed file '+name)
        paths[name]=digest
    files=set()
    for p in pack.rglob('*'):
        require(not p.is_symlink() and p.stat().st_uid==os.getuid() and
                not p.stat().st_mode&0o022 and (p.is_dir() or p.is_file()),
                'unexpected object or permissions in sealed package')
        name=p.relative_to(pack).as_posix()
        if p.is_file() and not re.fullmatch(r'shutdown\.[0-9a-f]{32}',name):
            files.add(name)
    runtime=paths.get('build/engines/hy41/runtime.sha256')
    require(files==set(paths)|{'live.sha256'} and paths.get('assets.json')==ASSETS and
            runtime in (RUNTIME,PULSE_RUNTIME,TIMED_RUNTIME,SPLIT_RUNTIME,PAIRED_RUNTIME) and
            {'COMMIT','serve.sh','server.py','telemetry.py','vegajet-run',
             'engines/engines.json','engines/vegajet_profiles.json','build/engines/hy41/BUILT'}
            <=paths.keys(),'incomplete or unexpected G5 bridge package')
    entries=verify(build)
    require(not any(name.startswith('mod/d02/') for name in entries),'G prohibits D02 modules')
    host=PULSE_HOST if runtime in (PULSE_RUNTIME,TIMED_RUNTIME,SPLIT_RUNTIME,PAIRED_RUNTIME) else HOST
    if runtime in (PULSE_RUNTIME,TIMED_RUNTIME,SPLIT_RUNTIME,PAIRED_RUNTIME):
        require(attest.PAIRED_GUARD==PAIRED_GUARD,'G watcher identity changed')
        if pin==PAIRED_PACK:
            require(paths['telemetry.py']==RAS_READER,'wrong G RAS reader')
        bound={PAIRED_RUNTIME:(OLD_PAIRED if pin==OLD_PAIRED else PAIRED_PACK,PAIRED_GUARD),
               SPLIT_RUNTIME:(SPLIT_PACK,SPLIT_GUARD),TIMED_RUNTIME:(TIMED_PACK,TIMED_GUARD),
               PULSE_RUNTIME:(PULSE_PACK,attest.PULSE_GUARD)}[runtime]
        require((pin,entries['guarded.py'])==bound and
                b'HY41 channel ' in (pack/'server.py').read_bytes(),
                'missing isolated observer for pulse-enabled G')
    require(entries.get('hy41_flash')==host and (pack/'COMMIT').read_text()==host+'\n'
            and all(paths['build/engines/hy41/'+k]==v for k,v in entries.items())
            and 'g-ram' in entries and (build/'g-ram').read_text()=='1\n',
            'wrong G5 host, runtime or checkpoint mode')
    assets=load(pack/'assets.json')
    ordered=''.join(row['sha256']+'  '+row['file']+'\n' for row in assets['files'])
    require(hashlib.sha256(ordered.encode()).hexdigest()==WEIGHTS,'wrong asset set')
    return pack


def manifest(pack):
    sources=[live.HERE/'g_live.py',HERE/'driver.py',HERE/'turns.py']
    raw=attest.manifest(SimpleNamespace(a=SimpleNamespace(sources=sources)),
                        live.PROJECT,pack,live.HERE)
    return {(str(live.PACK/Path(k).relative_to(pack)) if Path(k).is_relative_to(pack)
            else k):v for k,v in raw.items()}


def recorded_sources(pack,recorded):
    """Allow replay from the archived reader after the checkout advances.

    Only the local tools directory is relocatable. Rehash every file using
    the executing reader. Resolve the original source prefix from the known
    workstation checkout, never from untrusted receipt path components.
    """
    current=manifest(pack)
    if current==recorded:
        return live.HERE
    local=HERE.parents[1]
    original=Path('/srv/dev/projects/vj-hy41-cert-1229/tools/hy41').resolve()
    if local!=live.HERE.parent or local==original:
        return None
    moved={str(original/Path(k).relative_to(local)) if Path(k).is_relative_to(local)
           else k:v for k,v in current.items()}
    return original/'campaign' if len(moved)==len(current) and moved==recorded else None


def health(log,report,ready,ctx):
    launches=[]
    frames=[]
    for line in log.splitlines():
        if line.startswith('HY41 live '):
            event=obj(line[len('HY41 live '):])
            launches.append(event)
            frames.append(event['initial'])
        elif line.startswith('HY41 hardware ') or line.startswith('HY41 final '):
            frames.append(obj(line.split(' ',2)[2]))
    require(launches==[report['launch']]==[ready['launch']] and
            len(frames)==report['telemetry_samples']>=3,'incomplete launch or hardware log')
    require(log.count('HY41 shutdown '+report['job']+' requested')==1,'shutdown mismatch')
    inventory=[(x['uid'],x['errors']) for x in frames[0]['cards']]
    uids={k for k,_ in inventory}
    require(len(inventory)==len(uids)==3 and 'a000000000000003' in uids,'GPU inventory mismatch')
    for _,ras in inventory:
        require(set(ras)=={'umc','mmhub','gfx','sdma'} and ras['umc'].get('de')==0 and
                all(x.get('ue')==0 and all(type(v) is int and v>=0 and
                    (k not in ('ue','de') or v==0) for k,v in x.items())
                    for x in ras.values()),'incomplete or nonzero UE/DE evidence')
    for frame in frames:
        cards=frame['cards']
        require([(x['uid'],x['errors']) for x in cards]==inventory and
                all(0<x['watts']<=200 and 0<x['mem_mC']<72000 and
                    0<x['junction_mC']<81000 for x in cards),'hardware drift')
    start=frames[0]['monotonic_ns']
    stop=frames[-1]['monotonic_ns']
    gaps=[b['monotonic_ns']-a['monotonic_ns'] for a,b in zip(frames,frames[1:])]
    require(min(gaps)>0 and max(gaps)/1e9==report['observer_max_gap_seconds'],'sampling gap mismatch')
    exact(ready['health'],context=ctx,active_slots=1,waiting=0,status='ok',weights='stock',model='hy4.1-flash',
          g_session_mib=768,g_session_slots=8)
    exact(ready['models']['data'][0],max_model_len=ctx,context_length=ctx,id='hy4.1-flash')
    for f in [ready['health']['temperature'],*[t['temperature'] for t in report['attempts']]]:
        require(len(f)==5 and all(type(x) is int for x in f) and
                0<f[0]<72 and 0<f[1]<81 and 0<f[2]<126 and f[3] in (0,1) and
                start<=f[4]<=stop,'invalid health frame')
    prev=ready['health']['temperature'][4]
    prior=start/1e9
    for t in report['attempts']:
        m,j,raw,pause,ts=t['temperature']
        require(m<=65 and j<=74 and raw<=118 and pause==0 and
                prev<=ts and 0<=t['start']-ts/1e9<=.8 and t['wall']>0 and
                prior<=t['start'] and t['start']+t['wall']<=stop/1e9,
                'request temperature or time outside serial live gate')
        prev=ts
        prior=t['start']+t['wall']
    return start,stop


def provenance(job,build,data,stage,ctx,pin,reverse,drafts):
    exact(data,status='COLLECTED',drained=True,server_rc=0,stock=True,trace=2,reset=True,
          g_scope='paired',g_verdict='OBSERVED_MATCH',context=ctx,stage=stage,
          g_section=stage,g_reverse=reverse,g_drafts=drafts,pack=pin)
    require(not any(k in data for k in ('error','shutdown_error','shutdown_errors')),'failure recorded')
    require('selector' not in data,'G base-only selector')
    if pin in (OLD_PAIRED,PAIRED_PACK) and data.get('source_sha256')==live.SOURCE_SHA:
        require(data.get('weight_kind')=='stock','wrong G weights receipt')
    if pin in (SPLIT_PACK,OLD_PAIRED,PAIRED_PACK):
        require(data.get('guard_sha256')==(SPLIT_GUARD if pin==SPLIT_PACK else PAIRED_GUARD) and
                transcript.same(data.get('loaded_modules'),BASE_ONLY),'G base-only registration')
    require(re.fullmatch('[a-f0-9]{32}',data['job']),'invalid job')
    expected={'plan.json','job.json','prequeue.json','ready.json','server.log','ready.frame'}
    expected.update(f'turn-{i:03}.json' for i in range(len(data['attempts'])))
    evidence=data['evidence_sha256']
    receipts=expected-{'job.json','server.log'}
    require(expected==evidence.keys() and
            {p.name for p in job.iterdir()}==expected|{'live.json'} and
            data['receipt_sha256']=={k:evidence[k] for k in receipts} and
            data['server_sha256']==evidence['server.log'],
            'incomplete evidence set')
    for name,digest in evidence.items():
        p=job/name
        require(Path(name).name==name and p.is_file() and not p.is_symlink() and sha(p)==digest and
                p.stat().st_uid==os.getuid() and not p.stat().st_mode&0o022,
                'changed evidence file '+name)
        if name.endswith('.json'):
            load(p)
    ledger=load(job/'job.json')
    exact(ledger,id=data['job'],state='drained',uid=os.getuid(),mask=7,cards=[0,1,2],op='run',
          purpose='hy41-live',max_sec=int(data['command'][2]))
    exact(load(job/'prequeue.json'),blocked_by=[],jobs=[],requested=[0,1,2],queue_clear_cards=[0,1,2],
          result='preflight_passed',mode='managed',grants_ownership=False)
    pack=build.parents[2]
    recorded_here=recorded_sources(pack,data['input_hashes'])
    require(recorded_here,'changed source inputs or package')
    inputs={Path(p).name:h for p,h in data['input_hashes'].items()}
    require(len(inputs)==len(data['input_hashes']) and
            inputs['live.sha256']==pin and inputs['live.py']==data['source_sha256'],
            'missing launch or collector digest')
    expected_sources={p.name:sha(p) for p in (HERE/'driver.py',HERE/'turns.py',
                     HERE.parent/'compare.py',build/'runtime.sha256')}
    require(data['g_source_sha256']==expected_sources and
            all(inputs[k]==v for k,v in expected_sources.items()),'source or runtime digest changed')
    command=data['command']
    seconds,port=int(command[2]),int(command[6])
    require(180<=seconds<=21600 and 0<port<=65535 and command==[str(live.PROJECT/'card.sh'),
            'live',str(seconds),'30','--',str(live.PACK/'serve.sh'),str(port),str(ctx),
            '--stock','--reset-far-padding','--trace-committed','2','--g-replay'],'wrong card request')
    a=SimpleNamespace(pin=pin,ctx=ctx,stage=stage,seconds=seconds,out=job,overlay=False,reset=True,
                      prefix_ram=False,trace=2,g_replay=True)
    cases=[s['native_case'] for s in data['attempts']]
    require(set(cases)==data['event_sha256'].keys(),'wrong event keys')
    c=SimpleNamespace(a=a,port=port,report=copy.deepcopy(data),frozen_files=data['receipt_sha256'],
                      _source_sha=live.SOURCE_SHA,trace_count=data['native_count'],
                      frozen_events={k:data['event_sha256'][k] for k in cases})
    if 'channels' in data['launch']:
        start=load(job/'plan.json')
        if pin in (OLD_PAIRED,PAIRED_PACK) and data['source_sha256']==live.SOURCE_SHA:
            require(start.get('weight_kind')=='stock','wrong G weights plan')
        c.started_ns=start['client_started_ns']
        c.started_epoch_ns=start['client_started_epoch_ns']
    log=(job/'server.log').read_bytes().decode()
    transcript.snapshot(c,log,pack,recorded_here)
    require("collection_interval_ns" in c.report,"missing in-lease collection interval")
    attest.telemetry(c.report,log)
    if pin in (SPLIT_PACK,OLD_PAIRED,PAIRED_PACK):
        require(transcript.same(c.report.get('loaded_modules'),BASE_ONLY),'G replay loaded a non-base module')
    transcript.replay(c,log,pack)
    require(transcript.same(c.report,data),'replayed evidence differs')
    start,stop=health(log,data,load(job/'ready.json'),ctx)
    frame=(job/'ready.frame').read_text()
    require(re.fullmatch(r'[1-9]\d* [1-9]\d* [1-9]\d* 0 [1-9]\d*\n',frame),
            'invalid prequeue frame')
    m,j,raw,_,ts=map(int,frame.split())
    require(m<=56 and j<78 and raw<=116 and 0<ts<data.get('client_started_ns',start)<=start,
            'invalid admission readings or time')
    return start,stop


def paired(data,section,reverse):
    order=REVERSE if reverse else FORWARD
    if section=='probe':
        order={k:order[k] for k in ('A0','B0')}
    groups=['off','multi'] if section=='probe' else ['off','multi','forced']
    names=[mode+'-'+tag for mode in groups for tag in order]
    require([x['label'] for x in data['attempts']]==names and data['native_count']==len(names),
            'missing control, active hit, or forced miss')
    first={}
    expected=[]
    for r in data['attempts']:
        require(r['expected_reuse']==(order[r['tag']] if r['mode']=='multi' else 0),
                'unplanned hit')
        require(r['wall']>0 and not r.get('failed') and
                all(type(t) is int for t in r['ids']) and
                re.fullmatch('[a-f0-9]{64}',r['tool_sha256']),'incomplete turn or wire digest')
        control=first.setdefault(r['sha256'],r['label'])
        require(control.startswith('off-'),'missing uncached reference')
        if control!=r['label']:
            expected.append((control,r['label']))
    require(len(first)==(2 if section=='probe' else 6) and
            [(p['control'],p['label']) for p in data['pairs']]==expected and
            all(p['commits_match'] and p['diagnostic_match'] and p['wire_match'] for p in data['pairs']),
            'wrong or partial set of paired comparisons')
    return sum(order.values())


def bound_report(job,receipt,synthetic):
    """Trust the externally retained acquisition receipt, never the archive alone."""
    require(type(synthetic) is bool and type(receipt) is str and
            re.fullmatch('[a-f0-9]{64}',receipt),'missing independently retained receipt')
    require(job.is_absolute() and job.resolve()==job and job.stat().st_uid==os.getuid() and
            job.stat().st_mode&0o077==0,'private campaign output required')
    if synthetic:
        require(job.parent.name.startswith('.synthetic-g-'),'synthetic path required')
    else:
        require(job.parent==(live.ROOT/'cert-1229-1229').resolve() and
                re.fullmatch('[a-z0-9][a-z0-9_-]{1,63}',job.name),'not a campaign run')
    file=job/'live.json'
    require(file.is_file() and not file.is_symlink() and file.stat().st_uid==os.getuid() and
            file.stat().st_nlink==1 and file.stat().st_mode&0o022==0,'unsafe report')
    raw=file.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==receipt,'acquisition receipt differs')
    report=obj(raw)
    plan=load(job/'plan.json')
    require(report.get('synthetic_fixture',False) is synthetic and
            plan.get('synthetic_fixture',False) is synthetic,'synthetic evidence boundary')
    require(re.fullmatch('[a-f0-9]{64}',report.get('g_boot_sha256','')),'missing boot identity')
    return report


def gate(project,build,jobs,scope,pin,ctx=262144,drafts=False,*,receipts=None,synthetic=False):
    stages={'probe':[('probe',False)],'all':[('all',False)],'reverse':[('all',True)],
            'sequence':[('probe',False),('all',False)],
            'both-orders':[('probe',False),('all',False),('all',True)]}[scope]
    require(re.fullmatch('[a-f0-9]{64}',pin) and len(jobs)==len(stages),'pin or sequence mismatch')
    require(type(receipts) in (tuple,list) and len(receipts)==len(stages) and
            len(set(receipts))==len(receipts),'one independent digest per acquisition required')
    require(project==live.PROJECT.resolve(),'wrong historical replay project')
    require(synthetic or pin==PAIRED_PACK,'retired G acquisition profile')
    sealed(build,pin)
    prior=0
    inputs=None
    totals=[]
    metadata=[]
    boot=None
    leases=set()
    for job,(stage,reverse),receipt in zip(jobs,stages,receipts,strict=True):
        report=bound_report(job,receipt,synthetic)
        if boot is None:
            boot=report['g_boot_sha256']
        require(boot==report['g_boot_sha256'] and report['job'] not in leases,
                'different boot or reused lease')
        leases.add(report['job'])
        first,last=provenance(job,build,report,stage,ctx,pin,reverse,drafts)
        require(first>prior,'overlapping sessions or incorrect replay order')
        prior=last
        if inputs is None:
            inputs=report['input_hashes']
        require(inputs==report['input_hashes'],'mixed capture or package builds')
        totals.append(paired(report,stage,reverse))
        metadata.append(dict(stage=stage,reverse=reverse,live_sha256=receipt,
            turns=report['native_count'],pair_count=len(report['pairs']),
            load_us=sum((t['load'] or {}).get('us',0) for t in report['attempts']),
            save_us=sum(s['us'] for t in report['attempts'] for s in t['saves']),
            max_resident_bytes=max(s['resident'] for t in report['attempts'] for s in t['saves'])))
    result=analyze(jobs,project,build)
    sealed(build,pin)
    require(all(sha(j/'live.json')==m['live_sha256'] for j,m in zip(jobs,metadata,strict=True)),
            'changed report during replay')
    require(result['all_compared_pairs_match'] and result['all_replicas_match'] and
            [r['restored_rows'] for r in result['observed']]==totals,
            'diagnostic or transfer mismatch')
    return dict(result='SYNTHETIC_MATCH' if synthetic else 'SCOPED_MATCH',
                synthetic_fixture=synthetic,boot_sha256=boot,
                scope=scope,drafts=drafts,context=ctx,pin=pin,
                runtime=sha(build/'runtime.sha256'),jobs=metadata,audit=result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope',choices=('probe','all','reverse','sequence','both-orders'),required=True)
    parser.add_argument('--pin',required=True)
    parser.add_argument('--receipt',action='append',required=True,metavar='LIVE_SHA256',
                        help='one independently retained live.json digest per supplied job, in order')
    parser.add_argument('--ctx',type=int,choices=(262144,1048576),default=262144)
    parser.add_argument('--drafts',action='store_true')
    parser.add_argument('project',type=Path)
    parser.add_argument('build',type=Path)
    parser.add_argument('jobs',type=Path,nargs='+')
    a=parser.parse_args()
    try:
        result=gate(a.project.resolve(),a.build.resolve(),a.jobs,a.scope,a.pin,a.ctx,a.drafts,
                    receipts=a.receipt)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,TypeError,KeyError,IndexError,OSError) as exc:
        sys.exit(f'Incomplete or mismatched G evidence: {exc}')
