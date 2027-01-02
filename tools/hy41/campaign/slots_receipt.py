#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""After launcher exit, bind one bounded stock observation to its own drained job."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import subprocess

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'slots'))
import canary_slots as probe
from canary import sha, write
from compare import SCHEMAS,require
from transcript import same,admission_frame,clear_queue
from drain import strict_json

IDS=('a000000000000001','a000000000000002','a000000000000003')
PROJECT=Path('/srv/dev/projects/hy41-flash')
ROOT=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
MODEL=Path('/srv/ai/work/hy41-cert-1229-1229')
QUEUE='/usr/local/bin/gpuq'
SECONDS=180
TIMEOUT=145
WAIT=3600
NS=10**9
MAX_SHIFT_NS=100_000_000
WATCHER_MIN_NS=2_000_000
MCLK=1140
DESCRIPTION='Checks two independent raw sequences against separate serial results while monitoring all three cards'
FOUR_DESCRIPTION='Checks four independent raw sequences against separate serial results while monitoring all three cards'
PAYLOAD=probe.HERE/'canary_slots.py'
WORK=PROJECT/'prod/work'
OPS=PROJECT.parent/'vegajet-ops'
OUTER_GUARD=Path('/srv/dev-bulk/vj-ds41-swarm/live_ds41/08c4a71e/guarded.py')
INBOX=WORK/'INBOX.md'
# The project checkout's historical alternate is missing on this machine.
# card.sh runs git rev-parse before emitting its terminal tail.
GIT_NOTICE=(b'error: unable to normalize alternate object path: '
            b'/srv/dev-bulk/vj-swarm/verified-src-v25-final/.git/objects\n')
ROOM_CAP=31534874624
SLAB_ALIGNMENT=2**21
RESERVE=200*2**20

def client_argv():
    require(Path(sys.executable).resolve()==Path('/usr/bin/python3').resolve() and os.getuid()>0,
            'wrong system interpreter or account')
    return [sys.executable,'-I','-B',str(PAYLOAD),'--root',str(ROOT),'--model',str(MODEL)]

def width_for(slug):
    match=re.fullmatch(r'slots([24])[a-z0-9]{1,14}',slug)
    require(match,'invalid bounded run name')
    return int(match[1])

def variant_for(slug):
    if width_for(slug)==2:return probe
    import canary_stripes
    return canary_stripes

def description(slug):
    return FOUR_DESCRIPTION if width_for(slug)==4 else DESCRIPTION

def route(slug):
    program=client_argv()+['--out',str(ROOT/slug),'--timeout',str(TIMEOUT)]
    if width_for(slug)==4:program.append('--striped')
    check=['vj','check','hy41','-c','0,1,2','--',*program]
    command=['vj','run','hy41','prod',slug,'-c','0,1,2','-t',str(SECONDS),'-m','exact',
             '-d',description(slug),'--',*program]
    return dict(command=command,check_command=check,check_rc=0,cwd=str(WORK))

def source_ids(proof):
    executable=shutil.which('vj')
    require(executable and Path(executable).samefile(OPS/'vj'),'unrecognized vj executable')
    return {str(p):sha(p) for p in (HERE/'slots_run.py',PAYLOAD,HERE/'slots_receipt.py',
            probe.HERE/'canary_stripes.py',probe.HERE/'stripe_results.py',HERE/'stripe_serial.py',
            HERE/'crosscheck.py',HERE/'postboot.py',
            HERE/'telemetry.py',HERE/'transcript.py',HERE/'drain.py',HERE/'attest.py',HERE/'live.py',
            PROJECT/'card.sh',PROJECT/'loop.py',PROJECT/'hwsum.py',OUTER_GUARD,INBOX,
            OPS/'vj',OPS/'check.py',proof)}

def check_output(slug):
    # check.command reports the fresh output directory and no other missing path.
    return f'note: {ROOT/slug} does not exist yet\nCHECKS PASS\n'.encode()

def project_output(queue,slug,log,raw,inbox):
    """Reconstruct card.sh's exact tail, including its 400-byte cut per line."""
    require(raw.endswith(b'\n') and b'\x00' not in raw and b'\r' not in raw,
            'truncated project transcript')
    tail=b''.join(line[:400]+b'\n' for line in raw[:-1].split(b'\n')[-60:])
    # tail -n 8 preserves a missing final LF in INBOX.md.
    lines=inbox.split(b'\n')
    post=b'\n'.join(lines[-(8+int(inbox.endswith(b'\n'))):])
    suffix=tail+f'rc=0 log={log}\n'.encode()+post
    require(queue in (check_output(slug)+suffix,check_output(slug)+GIT_NOTICE+suffix),
            'project route not confirmed by the exact card.sh tail')

def validate_submission(slug,read):
    from slots_run import PROOF,PROOF_SHA,FROZEN
    expected=route(slug)
    sources=source_ids(PROOF)
    require(sources[str(PROOF)]==PROOF_SHA and sources[str(PAYLOAD)]==FROZEN,
            'unknown bounded proof or canary')
    require(same(strict_json(read('cmd')),dict(expected,sources=sources)),
            'unrecognized command, precheck route or sources')
    require(read('check')==check_output(slug),'wrong vj check transcript')
    submit=strict_json(read('submit.json'))
    require(type(submit) is dict and set(submit)=={'submitted_ns','files'} and
            type(submit['submitted_ns']) is int and submit['submitted_ns']>0 and
            same(submit['files'],{key:hashlib.sha256(read(key)).hexdigest() for key in
                 ('cmd','prequeue.json','start.frame','check')}),'admission evidence changed')
    return submit['submitted_ns'],sources

def hardware(frames,job):
    require(len(frames)>=3,'missing hardware samples')
    prev=None
    intervals=[]
    clocks=[[] for _ in IDS]
    fields={'epoch','monotonic_ns','cards'}
    # Unbracketed serial history is a control only. Every slots_run observation
    # has its own wall-clock bracket, including the two edge observations.
    if job['purpose'].startswith('hy41-prod-slots') or 'clock' in frames[0]:fields.add('clock')
    for f in frames:
        require(type(f) is dict and set(f)==fields,'unsuccessful outer observation')
        c=f['cards']
        require(type(c) is list and all(type(row) is dict and set(row)=={
                'uid','sclk','mclk','watts','mem_mC','junction_mC','errors'} for row in c)
                and tuple(row['uid'] for row in c)==IDS,'wrong MI50 inventory or missing Card 48')
        require(type(f['monotonic_ns']) is int and 0<f['monotonic_ns']<2**63 and
                type(f['epoch']) is float and math.isfinite(f['epoch']) and f['epoch']>0,
                'missing sample time')
        if prev is not None:
            gap=(f['monotonic_ns']-prev['monotonic_ns'])/1e9
            require(0<gap<=3 and f['epoch']>prev['epoch'] and
                    abs(f['epoch']-prev['epoch']-gap)<.1,'missing or reversed telemetry')
            intervals.append(gap)
        prev=f
        for i,row in enumerate(c):
            require(type(row['watts']) in (float,int) and row['watts']==200 and
                    type(row['mem_mC']) is int and 0<row['mem_mC']<72000 and
                    type(row['junction_mC']) is int and 0<row['junction_mC']<81000,'cap or temperature failure')
            errors=row['errors']
            require(same(errors,frames[0]['cards'][i]['errors']) and
                    set(errors)=={'umc','gfx','sdma','mmhub'},'RAS change')
            for name,counts in errors.items():
                require(set(counts)==({'ce','ue','de'} if name=='umc' else {'ce','ue'}) and
                        all(type(v) is int and 0<=v<2**64 and (k=='ce' or v==0)
                            for k,v in counts.items()),'incomplete or unsafe RAS')
            require(type(row['sclk']) is int and 0<row['sclk']<=1725 and
                    type(row['mclk']) is int and row['mclk']==MCLK,'clock policy mismatch')
            if f is frames[0]:
                require(row['sclk']==1725 and row['mem_mC']<=56000 and row['junction_mC']<78000,
                        'invalid hardware admission')
            clocks[i].append([row['sclk'],row['mclk']])
    require(all(clocks),'no clock evidence')
    require(frames[0]['epoch']-1<=job['created']<job['changed']<=frames[-1]['epoch']+1,
            'hardware samples do not enclose this reservation')
    return dict(count=len(frames),maximum_gap=max(intervals),clocks=[
        dict(minimum=list(map(min,zip(*rank))),maximum=list(map(max,zip(*rank)))) for rank in clocks])

def identity(jobs,job_id,slug):
    require(re.fullmatch(r'[0-9a-f]{32}',job_id) and re.fullmatch('[a-z0-9]{2,28}',slug),
            'invalid queue identity')
    rows=[row for row in jobs if row['id']==job_id]
    require(len(rows)==1,'missing or ambiguous owned ledger row')
    r=rows[0]
    for k,v in dict(uid=os.getuid(),mask=7,cards=[0,1,2],op='run',purpose='hy41-prod-'+slug,
                    max_sec=SECONDS,power_cap=200,loads=1,campaign=False,wait=WAIT).items():
        require(same(r[k],v),'broker claim mismatch '+k)
    if slug.startswith('slots'):
        require(r.get('session')==description(slug) and r.get('description')==description(slug),
                'different job description')
    require(type(r['created']) is int and type(r['changed']) is int and
            0<r['created']<=r['changed'],'broker clock mismatch')
    return r

def drained(job,slug):
    for _ in range(12):
        data=strict_json(subprocess.check_output([QUEUE,'ledger'],timeout=8))
        r=identity(data['jobs'],job,slug)
        if r['state']=='drained':return r
        time.sleep(1)
    raise ValueError('failed to confirm exact job drain')

def grant(log,job):
    """A complete broker document must be first and alone before the next record."""
    require(log.startswith('{') and '\r' not in log and '\x00' not in log,
            'missing or misplaced verification')
    # raw_decode locates the boundary only. Strictly decode every key and value.
    _,end=json.JSONDecoder().raw_decode(log[:4096])
    document=strict_json(log[:end])
    require(log[end:end+1]=='\n' and set(document)=={'job'} and
            type(document['job']) is dict,'malformed verification')
    rest=log[end+1:]
    require(rest and '{' not in rest and '}' not in rest,'second or truncated verification')
    record=document['job']
    stamp=record.get('changed')
    require(type(stamp) is int and job['created']<=stamp<job['changed'] and
            stamp-job['created']<=WAIT and job['changed']-stamp<=SECONDS,
            'invalid reservation time or budget')
    expected={k:job[k] for k in ('id','uid','mask','cards','created','power_cap')}
    expected.update(changed=stamp,state='reserved',mclk_mhz=MCLK)
    require(same(record,expected),'wrong job on the card side')
    return record,rest

def supplemental(rows):
    """card.sh includes 12 s on either side, outside the strict grant interval."""
    if rows==['HW no samples']:return
    require(len(rows)==3,'incomplete supplemental hardware summary')
    sample=r'sclk (\d+) mclk (\d+) cap (\d+(?:\.\d+)?) W TMem (\d+) C'
    seen=r"(\['[0-9.]+'(?:, '[0-9.]+')*\])"
    for i,row in enumerate(rows):
        match=re.fullmatch(rf'HW card {i} before: {sample} \| sclk seen {seen} mclk seen {seen} '
                           rf'cap seen {seen} TMem max (\d+) \| after: {sample}',row)
        require(match,'malformed supplemental hardware summary')
        vals=match.groups()
        for before,after,encoded,accept in zip(vals[:3],vals[8:11],vals[4:7],(
                lambda v:v.isdigit() and 0<int(v)<=1725,
                lambda v:v==str(MCLK),
                lambda v:bool(re.fullmatch(r'200(?:\.0+)?',v))),strict=True):
            values=strict_json(encoded.replace("'",'"'))
            require(values==sorted(set(values)) and before in values and after in values and
                    all(accept(v) for v in values),'supplemental clocks or power require reconciliation')
        peak=int(vals[7])
        require(0<int(vals[3])<=peak<72 and 0<int(vals[11])<=peak,
                'supplemental temperature requires reconciliation')

def iron_record(data,slug):
    """Select the exact printf record by slug without normalizing byte boundaries."""
    # card.sh appends one tab-separated ASCII record ending in LF. Other
    # lanes may append while we collect. Only bind our own complete record.
    marker=b'\tprod\t'+slug.encode('ascii')+b'\t'
    require(data.count(marker)==1,'missing or duplicate IronGate launch')
    pos=data.index(marker)
    start=data.rfind(b'\n',0,pos)+1
    end=data.find(b'\n',pos)
    record=data[start:end+1]
    require(re.fullmatch(rb'[\t -~]+\n',record) and
            record.split(b'\t')[1:3]==[b'prod',slug.encode('ascii')],
            'invalid IronGate record framing')
    return record


def iron_time(row,frames,clocks,started,submitted):
    """Intersect the child's possible starts with the actual card.sh clock."""
    field=re.fullmatch(r'sec=([1-9][0-9]*)',row[8])
    require(field and re.fullmatch('[a-f0-9]{4,40}',row[5]),'invalid IronGate row')
    seconds=int(field[1])
    drain=clocks['drained_epoch']
    reserved=clocks['reserved_epoch']
    low,high=clocks['offset_ns']
    first,last=clocks['child_timer_start_ns']
    duration=clocks['elapsed_ns']
    finish=int(frames[-1]['epoch'])
    # date +%s records b0 after the 10 s wait and e after return from gpuq.
    # A separate subsequent date invocation stamps the TSV. Never assume
    # e equals that later stamp or that the canary timer starts at b0.
    stamps=[t for t in range(drain,finish+1)
            if time.strftime('%m-%d %H:%M:%S',time.localtime(t))==row[0]]
    problem='IronGate duration or timestamp incompatible with child and reservation'
    require(len(stamps)==1,problem)
    stamp=stamps[0]
    def earliest(second):return second*NS-high
    def latest(second):return (second+1)*NS-low-1
    log_limit=min(frames[-1]['monotonic_ns'],latest(stamp))
    require(earliest(stamp)<=log_limit,problem)
    windows=[]
    for end in range(drain,stamp+1):
        begin=end-seconds
        if not reserved+10<=begin<=int(started):continue
        # The clock in reservation() already covers the setup, native
        # stages and final scan. Only refine its bounds, preserving a
        # common choice of e and b0 for both sides of the interval.
        start_floor=max(submitted+10*NS,earliest(begin))
        end_limit=min(log_limit,latest(end))
        drain_limit=min(end_limit,latest(drain))
        if (start_floor>latest(begin) or earliest(end)>end_limit or
                earliest(drain)>drain_limit):continue
        lo=max(first,start_floor)
        hi=min(last,drain_limit-duration)
        if lo<=hi:windows.append((lo,hi))
    # Since e >= drain, the drain upper bound is at least as tight as
    # e's for every possible e. Later starts can only narrow the window.
    require(windows and all(windows[0][0]<=lo<=hi<=windows[0][1] for lo,hi in windows),problem)
    return dict(clocks,child_timer_start_ns=list(windows[0]),
                iron=dict(seconds=seconds,logged_epoch=stamp))


def launcher(log,slug,job,path):
    probe.check_diagnostics(log.splitlines())
    controls=None
    if slug.startswith('slots'):
        first,sep,log=log.partition('\n')
        require(sep and first.startswith('CPU controls '),'missing bounded CPU controls')
        controls=strict_json(first.removeprefix('CPU controls '))
        require(type(controls) is dict and set(controls)==set(variant_for(slug).CASES),'wrong CPU controls')
    granted,log=grant(log,job)
    # The serial probe prints two arguments. The bounded probe also prints
    # a third, empty error field on success, yielding one trailing space.
    reported=re.findall(r'^OBSERVED_MATCH.*$',log,re.M)
    expected='OBSERVED_MATCH '+str(path/'result.json')
    require(len(reported)==1 and reported[0] in (expected,expected+' ') and
            (controls is None or log.startswith(expected+' \n')),
            'no unique bounded result')
    peaks=re.findall(r'^peak memory C (\[.*?\]) junction C (\[.*?\])$',log,re.M)
    require(len(peaks)==1,'missing or repeated outer heat receipt')
    if controls is not None:
        rows=log.splitlines()
        require(log.endswith('\n') and len(rows) in (3,5) and
                rows[1]==f'peak memory C {peaks[0][0]} junction C {peaks[0][1]}',
                'unexpected project result or hardware summary')
        supplemental(rows[2:])
    for encoded,stop in zip(peaks[0],(72,81)):
        values=strict_json(encoded)
        require(len(values)==3 and all(type(v) is int and 0<v<stop for v in values),'unsafe project guard')
    require(job['purpose']=='hy41-prod-'+slug and job['state']=='drained','job not drained')
    return granted,controls

def slab_capacity(body,usage):
    """Match both printed requests to the proven KFD slab after 2 MiB alignment."""
    _,_,native=probe.batch_monitor.arena_start(body,ROOM_CAP)
    # Both print %.3f BEFORE uint64_t(gib * 2^30) and align_up. Check
    # intersection of the displayed rounding bin with that integer preimage.
    milli=int(native.replace('.',''))
    require((2*milli+1)*2**30 >= 2000*(ROOM_CAP-SLAB_ALIGNMENT+1)
            and (2*milli-1)*2**30 < 2000*(ROOM_CAP+1)
            and len(usage)==3 and all(type(n) is int and 0<n<=ROOM_CAP-RESERVE for n in usage),
            'KFD request incompatible with the private slab and reserve')
    return dict(request_gib=native,capacity_bytes=ROOM_CAP,spare_after_reserve=[
        ROOM_CAP-n-RESERVE for n in usage])

def native_time(body,monitor,terminal_scan,width=2):
    """Steps are offset from before serial prefill, within the monitored child."""
    prompts=[int(n) for n in re.findall(
        r'^PRIVATE_PREFILL row=\d+ tokens=\d+ prompt_us=([1-9]\d*) copied=[01]$',body,re.M)]
    steps=probe.batch_monitor.timeline(body,width,probe.BUDGET)
    # stripe_watch.supervise reads one last RAS scan after child.wait().
    # Neither the cost of that scan nor its terminal marker is child time.
    interval=terminal_scan-monitor['launch']['before_ns']
    # Each prompt duration was independently rounded to a whole microsecond.
    require(monitor['launch']['after_ns']<terminal_scan<=monitor['ras']['last_ns']<=monitor['end_ns']
            and width in (2,4) and len(prompts)==width and len(steps)==probe.BUDGET and
            sum(prompts)*1000<=steps[0][0]+len(prompts)*500 and
            all(0<=a<b<=interval for a,b in steps) and
            all(a[1]<=b[0] for a,b in zip(steps,steps[1:])),
            'native steps or prefill outside monitored child lifetime')
    # STAGE samples use the engine-open origin. The batch clock starts
    # after setup and order acquisition, before its own serial prefill.
    startup=probe.batch_monitor.stages(body,width,interval-steps[-1][1])
    return dict(prefill_us=prompts,first_start_ns=steps[0][0],last_end_ns=steps[-1][1],
                startup=startup,launch_to_final_scan_ns=interval)

def address_checks(body,arena,width):
    """Replayed for the frozen arm, independent rows and fused far query only."""
    # Each rank checks 597 scalar descriptors per fresh row and 445 merged
    # descriptors once in this region. Striped routing additionally checks
    # 12 sparse layers * (5 private ops per row + one fused query), every pass.
    # See q08-eval/slots-receipts/after7/counts/run02 in the campaign archive.
    require(width in (2,4),'unsupported diagnostic width')
    rerouted=probe.BUDGET*12*(5*width+1) if width==4 else 0
    total=len(IDS)*(597*width+445+rerouted)
    records=[line for line in body.splitlines() if line.startswith('address check:')]
    require(arena['checked_launches']==total and records==[
        f'address check: {total} launches PASS',
        'address check: of these 123 @walk launches with 16 rows a sending group, 0 with 8, each as its arm asks'],
        'wrong native address checks')
    return total

def exchange_lines(base,capacity,variant):
    """Replay the fixed TP3 allocator through the final public reservation."""
    mib,page=2**20,4096
    cursor=int(base,16)
    def reserve(label,n,align=SLAB_ALIGNMENT):
        nonlocal cursor
        start=(cursor+align-1)&-align
        cursor=start+n
        require(n>0 and cursor<2**64,'VA overflow in '+label)
        return start
    # tools/hy41_engine.cpp calls prepare_compute(arena,24) on both hosts.
    # core/kfd_runtime.cpp reserves three local slabs, host staging, then
    # the peer regions. core/kfd_device.hpp has 4 destinations x 4 sources.
    for _ in IDS:reserve('local slab',capacity)
    reserve('staging',24*mib,page)
    payload=reserve('mailbox payload',4*4*2*2*mib)
    flags=reserve('mailbox flags',4*4*page,page)
    rings=[]
    for _ in IDS:
        reserve('HDP',page,page)
        reserve('AQL packets',2048*64)
        reserve('EOP',page,page)
        # CWSR is device-specific. Its 2 MiB-rounded span on this TP3 set
        # follows from the logged ring offsets in r2633b, r3497b,
        # serialfour1a, aftersplit1 and slots2a1. The raw size is unknown.
        reserve('CWSR span',22*mib)
        last_control=reserve('queue control',page)
        rings.append(reserve('kernarg ring',(2048+14336)*1024))
    if len(variant.CASES)==4:
        # alloc_vram page-rounds size and aligns every public BO >=2 MiB,
        # leaving 35 alignment gaps outside the aggregate payload byte count.
        size=(variant.results.BO_SIZE+page-1)&-page
        require(size>=SLAB_ALIGNMENT and len(variant.results.LAYERS)==12,'unknown public BO layout')
        for _ in range(3*len(variant.results.LAYERS)):reserve('striped public BO',size)
    # Mandatory queue control pages use MAP_FIXED_NOREPLACE at their GPU VA.
    # Linux x86_64 on this host reports 48 virtual bits, 4 KiB pages.
    # task_size_max() applies only to the CPU mappings, not GPU-only BOs.
    require(last_control+page<=2**47-page,'unmappable TP3 queue address')
    return [f'[vegajet::kfd] AllReduce: PEER_BAR_P2P PUSH-ONLY DUAL-BAR (payload @ {payload:#x} [COH-WC], flags @ {flags:#x} [UC])',
            *(f'[vegajet::kfd] GPU {i}: VJ_VRAM_KERNARG=uc: kernarg ring in CPU-visible VRAM @ {va:#x} '
              '(16384 KiB, COHERENT/MTYPE_UC), flush=sfence+HDP+readback' for i,va in enumerate(rings))]

def bounded_publications(stderr,monitor,ras):
    """Short parity probes accept only complete, unpaused paired Watch histories."""
    # The pinned ab376b29 guarded.py samples before stable_watcher_inputs
    # sleeps .002 s and records written after the sensor read and commit.
    # This applies to every attempt, including the first and final pulses.
    # The general diagnostic parser still validates pause/resume hysteresis.
    # A pause at any point makes this short control inconclusive.
    lines=stderr.partition('HY41NATIVE ')[0].splitlines()
    count=0
    for line in lines[1:-1]:
        if line.startswith('HY41PULSE '):
            fields=tuple(map(int,line.split()[1:]))
            require(len(fields)==7 and line=='HY41PULSE '+' '.join(map(str,fields)) and
                    fields[0]==count and WATCHER_MIN_NS<=fields[2]-fields[1]<=500_000_000,
                    'invalid paired watcher publication')
            count+=1
        elif line.startswith('HY41CHILD '):
            fields=tuple(map(int,line.split()[1:]))
            require(line=='HY41CHILD '+' '.join(map(str,fields)),'noncanonical child launch')
    require(count==monitor['frames'] and lines[-1]==f"peak HBM, junction, VrMem1 raw {monitor['peaks']}",
            'incomplete paired watcher publications')
    require(monitor['paused_frames']==0,'inconclusive bounded probe after thermal pause')
    # stripe_watch.Monitor.observe emits one sorted compact JSON object
    # followed by LF. Re-encode validated records to exclude alternate
    # separators, extra whitespace and inconsistent lexical forms.
    require(ras.endswith(b'\n') and b'\r' not in ras and all(
            line==json.dumps(strict_json(line),sort_keys=True,separators=(',',':')).encode()
            for line in ras[:-1].split(b'\n')),'noncanonical inner RAS record')


def native_framing(text):
    # All messages in the pinned diagnostics are ASCII, and each print
    # ends in LF. Python splitlines also recognizes VT, FF, NEL and other
    # separators which the producer never emits. TAB is used in /proc RAM.
    require(text.endswith('\n') and re.fullmatch(r'[\t\n -~]+',text),
            'unexpected native record framing')

def native_order(body,wanted,variant):
    """Match one ordered projection of stdout, independent of KFD stderr."""
    native_framing(body)
    names=tuple(variant.CASES)
    width=len(names)
    striped=width==4
    capacity=variant.results.CAP-variant.results.PUBLIC if striped else ROOM_CAP
    base,_,size=probe.batch_monitor.arena_start(body,capacity)
    start=f'START address {base}, context 262144, arena {size} GiB'
    # The P2P mailbox and per-rank ring messages are native stdout,
    # unlike the independent driver START and module registration on stderr.
    left,separator,right=body.partition('STRIPED_RAS_END ')
    require(separator and left.count('[vegajet::kfd]')==4 and
            not any(x in right for x in ('[vegajet::kfd] AllReduce','[vegajet::kfd] GPU ')),
            'misplaced KFD initialization')
    # The outer JSON grant and the split stderr envelope have independent
    # parsers. Consume every line in between. An unfamiliar diagnostic must
    # never disappear through a prefix filter.
    require(left.count('STRIPED_RAS_START ')==1 and right.splitlines(),
            'missing bounded channel boundary')
    segment=left[left.index('STRIPED_RAS_START '):]
    records=iter(segment.splitlines()+['STRIPED_RAS_END '+right.splitlines()[0]])
    def take():
        line=next(records,None)
        require(line is not None,'truncated native lifecycle')
        return line
    def exact(value):
        require(take()==value,'native lifecycle out of order')
    def prefix(value):
        require(take().startswith(value+' '),'native schedule out of order at '+value)
    def trace(name,kind):
        row=take()
        event,fields=probe.parse_line(row+'\n')
        def value(key):
            item=fields[key]
            if key=='ids':return ','.join(map(str,item))
            if key in ('r0','r1','r2'):return f'{item[0]}:{item[1]}'
            return str(item)
        canonical=' '.join(k+'='+value(k) for k in SCHEMAS[event].split())
        require(event==kind and fields['case']==name and row==f'HY41V2 {kind} {canonical}',
                'native schedule out of order at HY41V2 '+kind+' case='+name)
        return fields
    def detail(name,phase):
        # Both selected cases and all striped cases have one full reader
        # and a detailed first target row. Canonical controls bind the bytes.
        for rank in range(len(IDS)):
            for kind,values in (('TILE',range(42)),('SELECT',range(0,512,32))):
                for i in values:
                    event=trace(name,kind)
                    require(event['phase']==phase and
                            event['rank']==rank and event['layer']==(41 if kind=='SELECT' else i)
                            and (kind!='SELECT' or event['offset']==i),'native trace out of order')
    prefix('STRIPED_RAS_START')
    for s in wanted[:6]:exact(s)
    for s in exchange_lines(base,capacity,variant):
        require(take()==s,'unexpected P2P mailbox or kernarg ring')
    exact(start)
    if striped:
        for s in variant.results.allocations():exact(s)
    startup=probe.batch_monitor.stages(body,width,TIMEOUT*NS)
    require(startup['capacity_bytes']==capacity,'startup and KFD capacities disagree')
    for s in probe.batch_monitor.stage_lines(body):exact(s)
    for s in wanted[8:-3]:exact(s)
    public=list(variant.results.taken()) if striped else []
    for i,s in enumerate(wanted[-3:]):
        exact(s)
        if striped:exact(public[i])
    for name in names:trace(name,'BEGIN')
    for i in reversed(range(width)):
        name=names[i]
        trace(name,'READER')
        detail(name,'reader')
        require(re.fullmatch(rf'PRIVATE_PREFILL row={i} tokens={variant.CASES[name]} prompt_us=[1-9][0-9]* copied=[01]',take()),
                'unexpected native prefill record')
    outputs={name:[] for name in names}
    for step in range(probe.BUDGET):
        for name in names:
            outputs[name].append(trace(name,'ROW')['id'])
            if step==0:detail(name,'verify')
    prefix('PRIVATE_BATCH')
    for step in range(probe.BUDGET):prefix(f'PRIVATE_STEP i={step}')
    # Both native_run.inc variants print %u with no padding. Compare the
    # exact list and all metadata against the committed rows in lockstep.
    for i,name in enumerate(names):
        trace(name,'END')
        ids=','.join(map(str,outputs[name]))
        exact(f'PRIVATE_RESULT case={name} slot={i} prompt={variant.CASES[name]} count={probe.BUDGET} ids={ids}')
    prefix('address check:')
    prefix('address check: of these')
    # hy41_engine.cpp reads four fields only if /proc/self/status opens.
    # This optional block is between the address checks and peer release.
    if any(line.startswith('RAM ') for line in segment.splitlines()):
        for key in ('VmLck','VmPin','VmHWM','RssAnon'):
            row=take()
            m=re.fullmatch(r'RAM '+key+r':\t *([0-9]+) kB',row)
            require(m and row==f'RAM {key}:\t{int(m[1]):8d} kB','invalid process memory summary')
    if striped:exact('STRIPED_RELEASE count=36')
    prefix('STRIPED_RAS_END')
    require(next(records,None) is None,'unaccounted native lifecycle event')

def native_plan(body,root,arena,variant):
    width=len(variant.CASES)
    striped=width==4
    room=(root/(variant.PLANNER if striped else 'slots/cpu-room-v2c')/'room.log').read_text()
    def markers(text):
        return [s for s in text.splitlines() if s.startswith((
            'PRIVATE_MODE ','context ','striped context ','ROOM card ','BOUNDED_ROOM ',
            'draft weights on ','ORDER of the weights:'))]
    wanted=markers(room)
    require(len(wanted)==6,'incomplete planner fixture')
    wanted+=['draft weights on the cards: Q8_0 only','ORDER of the weights: decode, 477 + 477 + 477 places held']
    serial=(root/'r2633b/server.log').read_text()
    baseline=re.findall(r'^ROOM card ([0-2]): (\d+) bytes behind the weights before the prefill$',serial,re.M)
    require([i for i,_ in baseline]==['0','1','2'],'incomplete control room evidence')
    extra=variant.results.LOCAL_EXTRA if striped else probe.EXTRA
    local=arena['local'] if striped else arena['bytes']
    wanted+=[f'ROOM card {i}: {int(n)+extra} bytes behind the weights before the prefill'
             for i,n in baseline]
    wanted+=[f'ROOM card {i}: {n} bytes taken of the arena' for i,n in enumerate(local)]
    require(markers(body)==wanted,'context, weights or private room plan drift')
    address_checks(body,arena,width)
    native_order(body,wanted,variant)

def reload_child(root,model,out,job,granted,controls):
    """Repeat the comparisons and loader checks over the actual final log."""
    width=width_for(out.name)
    striped=width==4
    variant=variant_for(out.name)
    paths,kernels=variant.preflight(root,model)
    refs,streams,loaded=variant.controls(root,kernels)
    require(len(variant.CASES)==width and tuple(refs)==tuple(variant.CASES) and
            all(len(x)==2 for x in refs.values()),'unequal control coverage')
    require(same(controls,{n:probe.boundary_bits(x[0]) for n,x in refs.items()}),
            'project controls differ from frozen serial cases')
    init=strict_json((out/'manifest.json').read_bytes())
    r=strict_json((out/'result.json').read_bytes())
    require(init.get('verdict')=='FAILED' and set(init)=={
            'verdict','device_certification','outer_drain_verified','provisional','stock',
            'speculation','cache','context','settings','timeout','prompt_sha256','slot_order',
            'width','budget','job','command','pins','started','modules','supervisor'},
            'incomplete initial manifest')
    for k,v in init.items():
        if k!='verdict':require(same(r[k],v),'changed initial field '+k)
    expected=set(init)|{'exit','elapsed','server_exit','server_sha256','supervisor_sha256',
                'monitor','arena','peaks_hbm_junction_vrmem1_raw','comparisons','comparison_summary'}
    if striped:expected.add('allocation')
    require(set(r)==expected and set(r['prompt_sha256'])==set(variant.CASES),
            'unexpected bounded result fields')
    require(same(r['modules'],variant.sources()),'changed probe source')
    fields=dict(verdict='OBSERVED_MATCH',device_certification=False,outer_drain_verified=False,
        provisional=True,job=job['id'],stock=True,speculation=False,cache='off',context=probe.CONTEXT,
        timeout=TIMEOUT,width=width,budget=probe.BUDGET,slot_order=list(variant.CASES),pins=variant.PINS,
        command=variant.command(root,paths,out),supervisor=probe.entrypoint(out.name),
        settings=probe.settings(),exit=0,server_exit=0)
    require(all(same(r[k],v) for k,v in fields.items()),'incomplete bounded run')
    require(not {'error','diagnostic_error','signals'}.intersection(r) and
            job['created']<=r['started']<=job['changed']+1,'invalid run interval')
    for name,n in variant.CASES.items():
        ids=variant.SLOTS[name].prompt if striped else probe.boundary(n)
        require(len(ids)==n and sha(out/(name+'.ids'))==probe.fingerprint(ids)[0]==
                r['prompt_sha256'][name],'changed slot input')
    raw=(out/'server.log').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==r['server_sha256'],'changed slot trace')
    native_framing(raw.decode('utf-8'))
    inside,records=grant(raw.decode('utf-8'),job)
    require(same(inside,granted) and records.startswith('STRIPED_RAS_START '),
            'inner grant does not match the project grant or supervisor')
    err=(out/'supervisor.log').read_bytes()
    require(hashlib.sha256(err).hexdigest()==r['supervisor_sha256'],'changed supervisor trace')
    native_framing(err.decode('utf-8'))
    monitor=probe.batch_monitor.parse(out,raw.decode(),err.decode())
    require(same(monitor,r['monitor']),'supervisor receipt drift')
    bounded_publications(err.decode(),monitor,(out/'ras.jsonl').read_bytes())
    body=raw.decode('utf-8')+err.decode('utf-8')
    peaks=re.findall(r'^peak HBM, junction, VrMem1 raw (\[[^]]+\])$',body,re.M)
    require(len(peaks)==1 and same(json.loads(peaks[0]),r['peaks_hbm_junction_vrmem1_raw'])
            and len(json.loads(peaks[0]))==3 and all(type(v) is int and 0<v<limit for v,limit in
                 zip(json.loads(peaks[0]),(72,81,126))),'temperature receipt mismatch')
    arena=(variant.results.arena(body,(root/variant.PLANNER/'room.log').read_text()) if striped
           else probe.arena(body,probe.EXTRA))
    require(probe.hsacos(body,kernels,root/probe.SUP)==loaded and same(arena,r['arena']),
            'module or allocation mismatch')
    native_plan(body,root,arena,variant)
    if striped:
        slab=dict(capacity_bytes=variant.results.CAP-variant.results.PUBLIC,
                  public_bytes=variant.results.PUBLIC,spare_after_reserve=arena['spare_after_reserve'])
    else:slab=slab_capacity(body,arena['bytes'])
    scan=strict_json((out/'ras.jsonl').read_bytes().splitlines()[-1])
    check={}
    lines=body.splitlines(True)
    good=(variant.results.audit(lines,refs,check) if striped else probe.audit_batch(lines,refs,streams,check))
    require(good and
            all(same(v,r[k]) for k,v in check.items()),'terminal comparisons differ')
    return dict(input_tokens=list(variant.CASES.values()),committed_each=probe.BUDGET,
                peaks=json.loads(peaks[0]),observations=check['comparison_summary'],monitor=monitor,
                started=r['started'],elapsed=r['elapsed'],inner_grant=inside,
                native_time=native_time(body,monitor,scan['start_ns'],width),slab=slab,
                width=width,striped=striped,arena=arena,allocation=check.get('allocation'))

def wall_offsets(frames):
    """Bound epoch minus monotonic with paired, independently bracketed reads."""
    bounds=[]
    prior=0
    for row in frames:
        before,epoch,after=row['clock']
        mono=row['monotonic_ns']
        report=round(row['epoch']*NS)
        require(all(type(x) is int and x>0 for x in (before,epoch,after,mono)) and
                prior<mono<=before<=after<=mono+MAX_SHIFT_NS and
                -1024<=epoch-report<=MAX_SHIFT_NS and epoch-before>=report-mono-1024,
                'invalid outer wall clock bracket')
        # Epoch floats lose sub-microsecond precision. Both independent reads
        # must give the same offset to within the existing 100 ms clock limit.
        bounds.extend((epoch-after,epoch-before,report-mono))
        prior=after
    require(max(bounds)-min(bounds)<MAX_SHIFT_NS,'outer clock excursion')
    return min(bounds)-1024,max(bounds)+1024

def reservation(frames,submitted,job,granted,monitor,ras,started,elapsed):
    """Keep waiting, integer-second reservation transitions and child time distinct."""
    low,high=wall_offsets(frames)
    reserved=granted['changed']
    first=reserved*NS
    # Broker transitions use integer unixepoch(). A drain logged at D happened
    # in [D,D+1). The active job may never exceed its own 180 second budget.
    stop=min(job['changed']+1,reserved+1+SECONDS)*NS
    require(job['created']<=reserved<job['changed'] and reserved-job['created']<=WAIT and
            job['changed']-reserved<=SECONDS and submitted+low<(job['created']+1)*NS and
            frames[-1]['monotonic_ns']+high>=job['changed']*NS,
            'reservation, queue wait or drain outside observer interval')
    launch=monitor['launch']
    marks=(monitor['start_ns'],launch['sample_ns'],launch['before_ns'],launch['after_ns'],
           ras[-1]['start_ns'],ras[-1]['end_ns'],monitor['end_ns'])
    require(all(type(x) is int and first<=x+low and x+high<stop and
                frames[0]['monotonic_ns']<x<frames[-1]['monotonic_ns'] for x in marks)
            and all(a<=b for a,b in zip(marks,marks[1:])),
            'batch not wholly inside the reserved interval')
    require(type(started) is float and type(elapsed) is float and 0<elapsed<=TIMEOUT,
            'invalid bounded child timer')
    stamp=round(started*NS)
    duration=round(elapsed*NS)
    # card.sh waits ten seconds after admission. The canary starts its
    # monotonic timer before CPU validation, then writes 'started' as an
    # epoch after validation. 'started + elapsed' double-counts setup.
    # The integer reservation second may precede the submission stamp
    # by almost a second. Sleep also starts strictly after submission.
    earliest=max(submitted+10*NS,first+10*NS-high,marks[-1]-duration)
    latest=min(stamp-low,marks[0],frames[-1]['monotonic_ns']-duration,
               stop-low-duration-1)
    require(first+10*NS<=stamp<=marks[0]+high and earliest<=latest,
            'child start and elapsed cannot cover the observed batch within its grant')
    return dict(wait_seconds=reserved-job['created'],reserved_epoch=reserved,
                drained_epoch=job['changed'],reserved_seconds=job['changed']-reserved,
                offset_ns=[low,high],child_timer_start_ns=[earliest,latest],
                elapsed_ns=duration,monitored_ns=marks[-1]-marks[0])

def correlate(prequeue,frame,submitted,frames,monitor,ras,job,granted,started,elapsed):
    """Tie admission, reservation, inner RAS and child launch to one boot clock."""
    require(clear_queue(prequeue),'wrong queue eligibility')
    t=admission_frame(frame)
    require(len(frames)>=3 and all(type(f.get('clock')) is list and len(f['clock'])==3 and
            all(type(n) is int and n>0 for n in f['clock']) for f in frames),
            'missing or malformed observer bracket')
    require(type(submitted) is int and
            t+WATCHER_MIN_NS<=frames[0]['monotonic_ns']<=frames[0]['clock'][2]<=submitted<=t+750000000,
            'stale prequeue thermal sample')
    # slots_run.submit stamps submission before the first in-process
    # observation. Each later loop observation follows proc.wait(timeout=1).
    # The post-exit observation is immediate. Bound two float monotonic()
    # reads to two ULPs at this uptime, as in the inner supervisor.
    require(submitted<=frames[1]['monotonic_ns'],
            'outer observation precedes submission')
    first,last=frames[0],frames[-1]
    rounding=2*math.ceil(math.ulp(last['monotonic_ns']/NS)*NS)
    require(all(b['monotonic_ns']>=a['clock'][2]+NS-rounding
                for a,b in zip(frames[1:-2],frames[2:-1])),
            'outer observer interval too short for wait')
    launch=monitor['launch']
    require(submitted<monitor['start_ns']<=launch['sample_ns']<=launch['before_ns']<=
            launch['after_ns']<monitor['end_ns']<=last['monotonic_ns'],'uncovered supervisor')
    require(abs((last['epoch']-first['epoch'])-(last['monotonic_ns']-first['monotonic_ns'])/1e9)<.1,
            'outer clock excursion')
    require(len(ras)==monitor['ras']['samples'] and ras[0]['start_ns']==monitor['start_ns'] and
            ras[-1]['end_ns']==monitor['ras']['last_ns'],'incomplete inner RAS evidence')
    for inside,outside in zip(ras[0]['cards'],first['cards'],strict=True):
        require(inside['uid']==outside['uid'] and same(inside['errors'],outside['errors']) and
                inside['cap_uw']==outside['watts']*1000000,'inner and outer RAS or cap disagree')
    return reservation(frames,submitted,job,granted,monitor,ras,started,elapsed)

def collect(slug,root=ROOT,model=MODEL):
    require(root==ROOT and model==MODEL,'unexpected bounded campaign or model')
    route(slug)
    out=root/slug
    read=lambda suffix:(root/(slug+'.'+suffix)).read_bytes()
    log=PROJECT/'prod/work/cards'/(slug+'.log')
    variant=variant_for(slug)
    files=[out/f for f in ('manifest.json','result.json','server.log','supervisor.log','ras.jsonl')]
    files+=[out/(name+'.ids') for name in variant.CASES]
    files+=[root/(slug+'.'+f) for f in ('queue','cmd','check','hw.jsonl','rc','prequeue.json',
                                      'start.frame','submit.json')]
    files+=[log,Path(__file__),HERE/'slots_run.py',HERE/'telemetry.py']
    before={str(p):sha(p) for p in files}
    submitted,sources=validate_submission(slug,read)
    data=strict_json((out/'manifest.json').read_bytes())
    job=identity([drained(data['job'],slug)],data['job'],slug)
    write(out/'job.json',job)
    before[str(out/'job.json')]=sha(out/'job.json')
    require(same(strict_json((out/'job.json').read_bytes()),job),'changed drain receipt')
    require(read('rc')==b'0\n','unsuccessful project exit')
    raw=log.read_bytes()
    granted,controls=launcher(raw.decode('utf-8'),slug,job,out)
    project_output(read('queue'),slug,log,raw,INBOX.read_bytes())
    ledger=PROJECT/'CARD-LOG.tsv'
    record=iron_record(ledger.read_bytes(),slug)
    entry=record[:-1].decode('ascii').split('\t')
    require(len(entry)==9 and entry[3:5]==['cards=0,1,2','rc=0'] and
            entry[7]==str(log) and entry[6].encode()==next(
                row for row in raw.splitlines() if row.startswith(b'peak memory C ')),
            'no matching IronGate launch')
    samples=(root/(slug+'.hw.jsonl')).read_bytes()
    require(samples.endswith(b'\n') and b'\r' not in samples,'truncated outer observations')
    frames=[strict_json(line) for line in samples.splitlines()]
    coverage=hardware(frames,job)
    require(not any(os.path.lexists(p) for p in (PROJECT/'CARDS_DOWN',PROJECT/'prod/work/NO-CARDS',
            Path.home()/'local-ai/run/TRIPPED')),'safety flag after run')
    counts=reload_child(root,model,out,job,granted,controls)
    clocks=correlate(strict_json(read('prequeue.json')),read('start.frame'),submitted,frames,
              counts['monitor'],[strict_json(line) for line in (out/'ras.jsonl').read_bytes().splitlines()],
              job,granted,counts['started'],counts['elapsed'])
    clocks=iron_time(entry,frames,clocks,counts['started'],submitted)
    require(iron_record(ledger.read_bytes(),slug)==record,'IronGate record changed on validation')
    require(validate_submission(slug,read)==(submitted,sources),'submission changed on validation')
    require(all(sha(Path(p))==digest for p,digest in before.items()),'evidence changed on validation')
    scope='four Q8 private histories, striped packed layers, raw' if counts['striped'] else 'two Q8 private histories, raw'
    return dict(status='BOUNDED_RAW_MATCH',outer_drain_verified=True,scope=scope,device_certification=False,
                reservation=clocks,outer_grant=granted,submit_ns=submitted,sources=sources,
                hardware=coverage,job=job['id'],proof=counts,files=before,performance_claim=False)
