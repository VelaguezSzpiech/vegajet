# SPDX-License-Identifier: AGPL-3.0-only
"""Audit the entire terminal trace, including any traffic after the last answer."""
import hashlib
from drain import strict_json
import math
from pathlib import Path
import re
from compare import require
from transcript import decode_profile, digest_trace, snapshot, replay, weight_launch
from canary import sha, read_peaks

PULSE_GUARD='cd433de4debedffadca5293673b1b2bc9bb0a147b315c630d56378ad7a223798'
TIMED_GUARD='90393b72611897e59093a703a0a6ffbac1215770c7cf3d10a85cb7f127ce0299'
SPLIT_GUARD='bc3ca9b5bd623522b35c07eb82b2b74c0895cf77c0470fc9643ee2183537c3b9'
PAIRED_GUARD='ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
SPLIT_GUARDS=(SPLIT_GUARD,PAIRED_GUARD)
TIMED_GUARDS=(TIMED_GUARD,*SPLIT_GUARDS)
NATIVE=re.compile(rb'^HY41NATIVE ([1-9][0-9]*) ([0-9a-f]{64})\n',re.M)
CHILD=re.compile(r'HY41CHILD (0|[1-9][0-9]*) ([1-9][0-9]*) ([1-9][0-9]*) ([1-9][0-9]*) ([1-9][0-9]*)')
PULSE=re.compile(r'HY41PULSE (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) ([01])')
CHANNEL=re.compile(rb'^HY41 channel ([0-9a-f]{32}) (hardware|stderr) ([1-9][0-9]*) ([0-9a-f]{64})\n',re.M)
NATIVE_ONLY=(b'HY41R03 ',b'GSESSION ',b'HY41DECODE ',b'HY41ROUND ',b'address check:',
             b'engine ended',b'HY41 shutdown ',b'HY41 live ',b'HY41 final ',b'ready on ')

def child_diagnostics(data):
    """A distinct child stream is attached only after all guard records."""
    m=NATIVE.search(data)
    require(m and data.count(b'HY41NATIVE')==1,'missing or duplicate child diagnostics')
    prefix=data[:m.start()]
    body=data[m.end():]
    require(re.search(rb'\npeak HBM, junction, VrMem1 raw \[[0-9, ]+\]\n\Z',prefix) and
            b'[vegajet::kfd]' not in prefix,'child stderr mixed into supervisor stream')
    require(int(m[1])==len(body)<=32<<20 and body.endswith(b'\n') and
            hashlib.sha256(body).hexdigest()==m[2].decode(),'corrupt child diagnostics')
    require(b'[vegajet::kfd] hsaco manifest ok: ' in body and
            not any(s in body for s in (b'HY41PULSE',b'HY41CHILD',b'peak HBM, junction',
                                       b'HY41 channel ',b'HY41 hardware ')),
            'missing child KFD diagnostics or misplaced observer evidence')
    return dict(bytes=len(body),sha256=m[2].decode())

KFD=re.compile(rb'\[vegajet::kfd\] hsaco manifest ok: \(/srv/dev-bulk/builds/hy41/prod/live/build/engines/hy41/((?:p?mod/)(?:d02/)?[a-zA-Z0-9_+.-]+\.hsaco), ([0-9a-f]{64})\)')
KFD_START=re.compile(rb'\[vegajet::kfd\] START address 0x[0-9a-f]+ slide=[0-9]+ arena=[0-9]+\.[0-9]{3} GiB')
KFD_CODE=b'[vegajet::kfd] VJ_CODE_VRAM=1: kernel code in card memory'
# Decoded and prompt HSACOs in native registration order, including all
# three repetitions. Cross-checked with each sealed module's file hash.
BASE_MODULES='e036f983a73e4b892e2aea9791804e903fc99fa47e5bef047869091ccce9a137'
DEEP_MODULE=(b'mod/d02/vj_hy41_d02.hsaco',b'e2d41201f29f20fb53fb5cb765c428e232e6bcd47442523e3977e2f81cb49778')

OVERLAYS={
    'hybrid-first-plane':(b'OVERLAY on: 339 tensors, 3232665600 bytes',
                          b'OVERLAY served: 101020800 of 101020800 units of 32 bytes, COMPLETE'),
    'q08-full':(b'OVERLAY on: 339 tensors, 3783942144 bytes',
                b'OVERLAY exact: 3783942144 of 3783942144 bytes, COMPLETE')}

def loader_lines(r,lines,raw):
    kind=weight_launch(r)
    require(r.get('weight_kind',kind)==kind,'contradictory loaded weights')
    expected=OVERLAYS.get(kind)
    require(raw.count(b'OVERLAY')==(2 if expected else 0),'missing or extra overlay record')
    if expected:
        require(len(lines)>2 and (lines[0],lines[-1])==expected,'partial or different overlay')
        return lines[1:-1]
    return lines

def module_proof(r,data,raw):
    """Validate the child's contents even if the producer short-wrote before sealing."""
    return _registration(data,raw,r)

def raw_stock_modules(data,raw):
    """Direct raw batch only. No HTTP, overlay or alternate decode modules."""
    require(b'OVERLAY' not in data and b'OVERLAY' not in raw and
            b'HY41DECODE' not in raw and b'HY41ROUND' not in raw and
            b'--hy41-decode' not in raw,'nonstock direct loader evidence')
    return _registration(data,raw,None)

def _registration(data,raw,report):
    m=NATIVE.search(data)
    require(m and data.endswith(b'\n'),'no complete native channel')
    prefix=data[:m.start()]
    body=data[m.end():]
    lines=body.split(b'\n')[:-1]
    if report is not None:lines=loader_lines(report,lines,raw)
    require(len(lines)>=3 and KFD_START.fullmatch(lines[0]) and lines[2]==KFD_CODE,
            'missing or misplaced GPU load banners')
    require(prefix.startswith(b'watcher trip 133 local stop 126\n') and
            raw.count(b'watcher trip ')==1 and
            all(raw.count(s)==body.count(s) for s in
                [b'hsaco manifest',b'[vegajet::kfd] START address',b'[vegajet::kfd] VJ_CODE_VRAM=']),
            'misplaced watcher or loader records')
    require(all(raw.count(s)==prefix.count(s) for s in (b'thermal pause ',b'thermal resume ')),
            'misplaced thermal transitions')
    modules=[]
    for row in lines[1:2]+lines[3:]:
        match=KFD.fullmatch(row)
        require(match,'torn or unexpected child diagnostic')
        modules.append(match.groups())
    selector=decode_profile(report) if report is not None else None
    deep=selector in ('D02','D01_D02')
    if deep:
        require(len(modules)==594 and all(modules[183*c+2]==DEEP_MODULE for c in range(3)),
                'missing D02 companion per rank')
        for i in (368,185,2):del modules[i]
    require(len(modules)==591 and modules[:182]==modules[182:364]==modules[364:546]
            and modules[546:561]==modules[561:576]==modules[576:591],
            'incomplete per-rank registration')
    canonical=b''.join(digest+b'  '+name+b'\n' for name,digest in modules)
    require(hashlib.sha256(canonical).hexdigest()==BASE_MODULES,'unknown module set or registration order')
    return dict(base=BASE_MODULES,per_rank=197+int(deep),d02=deep)

def channels(r,log):
    """Verify the two post-drain streams byte-for-byte, before parsing any sample."""
    raw=log.encode()
    split=r.get('guard_sha256') in SPLIT_GUARDS
    require(raw.count(b'HY41NATIVE')==int(split),'wrong child channel count')
    markers=list(CHANNEL.finditer(raw))
    if 'channels' not in r['launch']:
        require(not split and b'HY41 channel ' not in raw,'unexpected observer stream')
        return
    require(type(r['launch']['channels']) is int and r['launch']['channels']==1 and
            len(markers)==raw.count(b'HY41 channel ')==2,'missing observer channels')
    prefix=raw[:markers[0].start()]
    require(not any(s in prefix for s in [b'HY41PULSE',b'HY41CHILD',b'HY41 hardware ',b'peak HBM, junction']),
            'mixed native and observer output')
    pos=markers[0].start()
    observed={}
    for m,key in zip(markers,('hardware','stderr'),strict=True):
        require(m.start()==pos and m[1].decode()==r['job']==r['launch']['job']
                and m[2].decode()==key,'misordered or foreign observer stream')
        n=int(m[3])
        pos=m.end()+n
        data=raw[m.end():pos]
        digest=hashlib.sha256(data).hexdigest()
        require(0<n<=128<<20 and len(data)==n and data.endswith(b'\n') and
                digest==m[4].decode(),'corrupt observer stream')
        if key=='hardware':
            require(all(line.startswith(b'HY41 hardware ') for line in data.splitlines()),
                    'mixed hardware stream')
        else:
            if split:
                r['child_diagnostics']=child_diagnostics(data)
                r['loaded_modules']=module_proof(r,data,raw)
            require(not any(s in data for s in [b'HY41 hardware ',b'HY41V2 ',b'MEASURED ',b'ROWS entry '])
                    and not any(line.lstrip().startswith(NATIVE_ONLY) for line in data.splitlines()),
                    'mixed supervisor stream')
        observed[key]=dict(bytes=n,sha256=digest)
    require(raw[pos:].startswith(b'HY41 final '),'missing final sample after channels')
    r['observer_channels']=observed

def published(r):
    """Include process exit, broker drain and validation in published wall time."""
    if r.get('guard_sha256') not in TIMED_GUARDS:return
    end=r.get('final_ns')
    start=r['client_started_ns']
    job=r['ledger_row']
    # Allow the configured reservation, queue wait and both drain waits
    # (30 s cooperative and 100 s wrapper reap). Longer gaps are ineligible.
    require(type(end) is int and end>=r['hardware_interval_ns'][1]>start and
            end-start<=(job['max_sec']+job['wait']+130)*10**9 and
            type(r.get('wall')) is float and r['wall']==(end-start)/1e9 and
            end-start+r['client_started_epoch_ns']+100000000>=r['ledger_row']['changed']*10**9,
            'invalid final wall time or incomplete lease')

def clocks(r,frames):
    if 'channels' not in r['launch']:return
    job=r['ledger_row']
    begin,end=r['collection_interval_ns']
    start,ready=r['client_started_ns'],r['ready_ns']
    a,b=r['client_started_epoch_ns'],r['ready_epoch_ns']
    require(all(type(v) is int and v>0 for v in (begin,end,start,ready,a,b,job['created'],job['changed'])),
            'invalid observer clock')
    require(type(job.get('wait')) is int and job['wait']==30,'unrecognized wait interval')
    if r.get('guard_sha256') in TIMED_GUARDS or 'submitted_ns' in r:
        submitted=r.get('submitted_ns')
        require(type(submitted) is int and start<=submitted<=frames[0]['monotonic_ns']
                and (a+submitted-start-100000000)//10**9<=job['created'],
                'missing or unbound submission time')
    if r.get('guard_sha256') in TIMED_GUARDS or 'health_observed_ns' in r:
        seen=r.get('health_observed_ns')
        require(type(seen) is int and 0<=seen-r['ready_monotonic_ns']<=750000000 and seen<=ready,
                'missing, stale or future READY observation')
    require(start<=frames[0]['monotonic_ns']<=r['ready_monotonic_ns']<=ready<=begin<end
            <=frames[-1]['monotonic_ns'] and end-start<job['max_sec']*10**9
            and r['client_started_s']==start/1e9 and r['ready_seconds']==(ready-start)/1e9,
            'unbound client or READY time')
    # Broker epochs are in whole seconds. Client and observer sample epoch
    # and monotonic clocks in adjacent calls, in opposite orders.
    require(a//10**9<=job['created']<=frames[0]['epoch']<=b/1e9<=frames[-1]['epoch']
            <job['changed']+1 and job['changed']-job['created']<=job['max_sec']+job['wait']+1,
            'hardware or READY outside lease')
    delta=a-start
    require(abs((b-ready)-delta)<100000000 and all(
            abs(round(f['epoch']*1e9)-f['monotonic_ns']-delta)<100000000 for f in frames),
            'epoch and monotonic clocks disagree')
    published(r)

def windows(r):
    """Monotonic evidence inclusive of the last response, even on custom routes."""
    first,last=r['hardware_interval_ns']
    begin,end=r.get('collection_interval_ns',[first,last])
    require(type(begin) is int and type(end) is int and first<=begin<end<=last,
            'collection outside hardware telemetry')
    if 'collection_interval_ns' in r:
        require(r['ready_monotonic_ns']<=begin,'collection before READY')
        yield begin,end
    done=begin
    for turn in r.get('attempts',[]):
        if not ('start' in turn or 'wall' in turn):
            continue
        start,wall=turn.get('start'),turn.get('wall')
        require(all(type(v) in (float,int) and math.isfinite(v) and v>0 for v in (start,wall)),
                'missing or invalid HTTP interval')
        a,b=round(start*1e9),round((start+wall)*1e9)
        require(done<=a<b<=end,'HTTP interval outside monitored collection')
        if 'temperature' in turn:
            require(0<=a-turn['temperature'][4]<=750000000,'stale turn health')
        done=b
        yield a,b

def pulses(r,log):
    """Audit the independent high-rate producer in addition to the 1 Hz observer."""
    series=[x for x in log.splitlines() if 'HY41PULSE' in x]
    timed=r.get('guard_sha256') in TIMED_GUARDS
    if not timed:
        require('HY41CHILD' not in log,'unexpected launch evidence')
    if not timed and r.get('guard_sha256')!=PULSE_GUARD:
        require(not series,'pulse records with incompatible guard')
        return
    require(len(series)>=2,'missing heartbeat evidence')
    start,end=r['hardware_interval_ns']
    first=last=prior=None
    max_age=max_gap=pauses=0
    maxima=[0,0,0]
    observed={}
    publication={}
    admission=None
    paused=False
    for i,line in enumerate(series):
        m=PULSE.fullmatch(line)
        require(m,'malformed or failed heartbeat')
        seq,t,written,hbm,junction,vr,action=map(int,m.groups())
        require(seq==i and start<=t<=written<=end and written-t<=500000000 and
                line==f'HY41PULSE {seq} {t} {written} {hbm} {junction} {vr} {action}',
                'missing or slow heartbeat publication')
        if last is not None:
            require(t>last and written-prior<=750000000,'heartbeat coverage gap')
            max_gap=max(max_gap,written-prior)
        if first is None:first=t
        last,prior=written,t
        max_age=max(max_age,written-t)
        require(0<hbm<72 and 0<junction<81 and 0<vr<126,'unsafe heartbeat measurement')
        if hbm>=68 or junction>=78 or vr>=122:paused=True
        elif hbm<=64 and junction<=72 and vr<=116:paused=False
        require(int(paused)==action,'heartbeat hysteresis mismatch')
        observed[t]=[hbm,junction,vr,action,t]
        publication[t]=written
        if admission is None and hbm<=56 and vr<=116 and not action:
            admission=(i,t,written)
        pauses+=action
        maxima=list(map(max,maxima,[hbm,junction,vr]))
    require(first<=r['ready_monotonic_ns']<=prior and maxima==r['peaks'],'heartbeat range or peaks')
    seen=r.get('health_observed_ns',r.get('ready_ns',end))
    require(admission is not None and admission[1]<=r['ready_monotonic_ns'] and
            admission[2]<=seen,'no qualifying supervisor startup pulse')
    if timed:
        lines=[l for l in log.splitlines() if 'HY41CHILD' in l]
        require(len(lines)==1 and CHILD.fullmatch(lines[0]),'missing or malformed child launch')
        marker=lines[0]
        seq,t,lower,upper,pid=map(int,marker.split()[1:])
        require((seq,t)==admission[:2] and admission[2]<=lower<=upper<=t+500000000 and
                pid>1 and seq+1<len(series) and
                log.index(series[seq])<log.index(marker)<log.index(series[seq+1]) and
                upper<=int(series[seq+1].split()[2])<=r['ready_monotonic_ns']<=seen,
                'launch not bracketed by published cool and active supervisor samples')
        r['child_launch']=dict(sequence=seq,sample_ns=t,before_ns=lower,after_ns=upper,pid=pid)
    if 'launch' in r:
        require(log.rfind('\npeak HBM, junction, VrMem1 raw ')>log.rfind('HY41PULSE '),
                'peak before final pulse')
    def confirm(temp):
        require(type(temp) is list and len(temp)==5 and all(type(v) is int for v in temp)
                and observed.get(temp[4])==temp,'missing or changed health frame')
    confirm(r['ready_temperature'])
    require(r['ready_monotonic_ns']==r['ready_temperature'][4],'READY timestamp mismatch')
    require(publication[r['ready_monotonic_ns']]<=seen,'READY ahead of heartbeat publication')
    for turn in r.get('attempts',[]):
        if timed and r.get('stage')!='protocol':
            require({'temperature','start','wall'}<=turn.keys(),'missing measured turn interval')
        if 'temperature' in turn:
            confirm(turn['temperature'])
            if timed and 'start' in turn:
                h,j,vr,action,ts=turn['temperature']
                require(h<=65 and j<=74 and vr<=118 and action==0 and
                        publication[ts]<=round(turn['start']*1e9),
                        'unpublished or hot turn admission')
    for a,b in windows(r):
        require(first<=a and b<=prior+750000000,'heartbeat does not cover response')
    r['pulses']=dict(count=len(series),max_publication_ns=max_age,max_coverage_ns=max_gap,
                     pause_frames=pauses,first=first,last=prior)

def manifest(c,project,pack,here):
    files=[*(here/name for name in ('live.py','attest.py','drain.py','transcript.py','proposals.py')),here.parent/'determinism'/'compare.py',here.parent/'determinism'/'cases.py',
           here.parent/'determinism'/'canary.py',project/'card.sh',pack/'live.sha256',pack/'vegajet-run',
           pack/'server.py',pack/'serve.sh',pack/'assets.json',pack/'build/engines/hy41/runtime.sha256']
    files+=[here/'slot_policy.py',here/'paired_clock.py',*getattr(c.a,'sources',[])]
    return {str(p):sha(p) for p in files}

def telemetry(r,log):
    """Revalidate the physical TP3 inventory and readings on a retained run."""
    channels(r,log)
    r['peaks']=read_peaks(log)
    require(r['peaks'][1]<81 and type(r['server_rc']) is int and r['server_rc']==0
            and r['drained'] is True,'server exit or hard stop')
    final,=[strict_json(line[len('HY41 final '):]) for line in log.splitlines() if line.startswith('HY41 final ')]
    tags=[line.split(' ',2)[1] for line in log.splitlines() if
          line.startswith(('HY41 live ','HY41 hardware ','HY41 final '))]
    require(len(tags)>2 and tags==['live']+['hardware']*(len(tags)-2)+['final'],
            'hardware readings outside supervisor lifetime')
    frames=[r['launch']['initial']]+[strict_json(line[len('HY41 hardware '):]) for line in
            log.splitlines() if line.startswith('HY41 hardware ')]+[final]
    require(len(frames)>2,'no hardware samples')
    uidras=lambda row:[(x['uid'],x['errors']) for x in row['cards']]
    require([k for k,_ in uidras(final)]==['a000000000000001','a000000000000002','a000000000000003'],
            'unknown TP3 inventory or rank order')
    for row in frames:
        require(type(row['monotonic_ns']) is int and row['monotonic_ns']>0 and
                type(row['epoch']) in (int,float) and math.isfinite(row['epoch']) and row['epoch']>0,
                'bad hardware timestamp')
        for card in row['cards']:
            require(set(card['errors'])=={'umc','gfx','sdma','mmhub'},'missing RAS monitor')
            for block,counts in card['errors'].items():
                require({'ce','ue'}<=set(counts)<={'ce','ue','de'} and
                        (block!='umc' or 'de' in counts) and
                        all(type(v) is int and v>=0 and (k=='ce' or v==0) for k,v in counts.items()),
                        'invalid RAS counters')
            require(all(type(card[k]) is int and card[k]>0 for k in ('sclk','mclk','mem_mC','junction_mC'))
                    and type(card['watts']) in (int,float),'invalid clocks or sensor data')
    require(all(uidras(row)==uidras(final) for row in frames),'device or RAS change')
    require(all(0<x['watts']<=200 and 0<x['mem_mC']<72000 and 0<x['junction_mC']<81000
                for row in frames for x in row['cards']),'invalid cap or temperatures')
    gaps=[(b['monotonic_ns']-a['monotonic_ns'])/1e9 for a,b in zip(frames,frames[1:])]
    require(min(gaps)>0 and max(gaps)<=3,'out of order or missing hardware readings')
    first,last=frames[0]['monotonic_ns'],frames[-1]['monotonic_ns']
    if 'ready_monotonic_ns' in r:
        require(type(r['ready_monotonic_ns']) is int and first<=r['ready_monotonic_ns']<=last,
                'READY outside hardware telemetry')
    prev=r.get('ready_monotonic_ns',first)
    for turn in r.get('attempts',[]):
        if 'temperature' in turn:
            stamp=turn['temperature'][4]
            require(type(stamp) is int and prev<=stamp<=last,'turn outside hardware telemetry')
            prev=stamp
    r['hardware_interval_ns']=[first,last]
    clocks(r,frames)
    list(windows(r))
    r.update(telemetry_samples=len(frames),observer_max_gap_seconds=max(gaps))
    pulses(r,log)

def validate(c,log,project,pack,here):
    a=c.a
    r=c.report
    require(type(a.stage) is str and a.stage==r['stage'],'collector stage changed')
    raw=c.log.read_bytes()
    require(raw.decode()==log,'changed server transcript')
    r['server_sha256']=hashlib.sha256(raw).hexdigest()
    snapshot(c,log,pack,here)
    if not r.get('error'):
        require('collection_interval_ns' in r,'missing in-lease collection interval')
    telemetry(r,log)
    if not r.get('error') and r.get('guard_sha256')==PAIRED_GUARD:
        import paired_clock
        paired_clock.witness(r,log,(a.out/'ready.frame').read_bytes())
    require(not any((project/p).exists() or (project/p).is_symlink() for p in
                    ('CARDS_DOWN','prod/work/NO-CARDS')),'fault flag after certification')
    require(sha(pack/'live.sha256')==a.pin and r['input_hashes']==manifest(c,project,pack,here),
            'evidence collector or launch inputs changed during measurement')
    if a.trace and a.stage=='protocol':
        total=c.final_check(log)
        require(type(total) is int and total>0,'unverified protocol traffic')
        r['native_count']=total
    elif a.trace:
        replay(c,log,pack)
    expected=r.get('expected_turns')
    if expected is not None:require(len(r['attempts'])==expected,'partial collection')
    if r.get('require_pairs'):require(r['pairs'],'no aligned pairs')
    r['evidence_sha256']={p.name:sha(p) for p in a.out.iterdir() if p.is_file() and p.name!='live.json'}
    require(r['evidence_sha256']['server.log']==r['server_sha256'],'late transcript change')
    require(all(r['evidence_sha256'][name]==digest for name,digest in c.frozen_files.items()),
            'late evidence change')
    if not r.get('error'):
        r['status']='COLLECTED'
        if any(not v['commits_match'] or v.get('wire_match') is False for v in r['pairs']):
            r['status']='HOLD_DRIFT'
        elif any(not v['diagnostic_match'] for v in r['pairs']):
            r['status']='HOLD_STATE'
        elif not r.get('pairs') and a.trace:
            r['status']='OBSERVATION_ONLY'
