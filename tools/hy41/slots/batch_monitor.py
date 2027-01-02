#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Evidence for a foreground, one-shot TP3 batch. This mode has no HTTP READY."""
import hashlib
import math
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'campaign')]
import stripe_watch
import live
from live import attest,drain,require,sha

# The native and KFD START records use different channels and formats.
# Match reserved prefixes before values so a second, malformed claim is fatal.
NATIVE_START=re.compile(r'START address (0x[1-9a-f][0-9a-f]{0,15}), context 262144, arena ([0-9]{2}\.[0-9]{3}) GiB')
DRIVER_START=re.compile(r'\[vegajet::kfd\] START address (0x[1-9a-f][0-9a-f]{0,15}) slide=(0|[1-9][0-9]*) arena=([0-9]{2}\.[0-9]{3}) GiB')

def starts(text):
    return [s for s in text.splitlines() if 'START address' in s or
            s.lstrip().startswith(('START','[vegajet::kfd] START'))]

def arena_start(body,capacity):
    """The runtime reserves one aligned slab for each of the three ranks."""
    records=starts(body)
    native=[m for s in records if (m:=NATIVE_START.fullmatch(s))]
    driver=[m for s in records if (m:=DRIVER_START.fullmatch(s))]
    require(len(records)==2 and len(native)==len(driver)==1,'ambiguous or malformed START')
    base,size=native[0].groups()
    va,slide,request=driver[0].groups()
    cursor=int(base,16)
    # core/kfd_runtime.cpp starts at max(common GPUVM base, 64 GiB).
    # Slide is cursor >> 39, including when there was no room to slide.
    require(base==va and size==request and cursor>=0x1000000000 and cursor%0x200000==0
            and cursor>>39==int(slide) and type(capacity) is int and capacity>0
            and cursor+3*capacity<2**64,'impossible native or KFD arena start')
    return base,int(slide),size

def channels(stdout,stderr,width):
    left,right=starts(stdout),starts(stderr)
    require(width in (2,4) and len(left)==len(right)==1 and NATIVE_START.fullmatch(left[0])
            and DRIVER_START.fullmatch(right[0]),'missing or misplaced START record')
    require(not any(k in stderr for k in ('PRIVATE_','HY41V2','STRIPED_','ROOM card ',
            'BOUNDED_ROOM','address check:','ORDER of the weights:','draft weights on ')),
            'native events in supervisor stderr')
    require(not any(line.lstrip().startswith(STAGE_TAGS) for line in stderr.splitlines()),
            'native stages in supervisor stderr')
    if width==2:
        require(all('STRIPED_' not in line or re.fullmatch(
            r'STRIPED_RAS_(?:START [0-9]+|END [0-9]+ [0-9]+)',line)
            for line in stdout.splitlines()),'unexpected striped evidence in replicated mode')
    arena_start(stdout+stderr,31534874624 if width==2 else 30410801152)

# The exact intervening allocations are independent of request token counts.
# slots2a1 records the replicated display. For the striped display intersect
# each serialfour1a +/- 0.0005 GiB bin with the corresponding slots2a1 bin
# shifted back by 2,340,096,000 bytes. Add 1,458,456,576 local bytes. Both
# endpoints of each interval round to the same value (test_batch_monitor).
STAGE_SLAB={
    2:(31534874624,(27624,27562,27542,28372,28310,28281)),
    4:(30410801152,(26803,26741,26721,27551,27489,27460)),
}
STAGE_TAGS=('STAGE','experts ','loaded ','card ','draft weights on ','ENGRAM ','q8s ','ORDER of the weights:')

def stage_lines(body):
    """Exactly one contiguous sequence from the first STAGE through ORDER."""
    lines=body.splitlines()
    indices=[i for i,line in enumerate(lines) if line.lstrip().startswith(STAGE_TAGS)]
    require(len(indices)==17 and indices[-1]-indices[0]==16,'missing or misplaced startup evidence')
    return lines[indices[0]:indices[-1]+1]

def stages(body,width,available_ns):
    """Minimum elapsed startup time in the three-rank producer's clock domain."""
    require(type(width) is int and width in STAGE_SLAB and type(available_ns) is int,
            'invalid bounded stage identity')
    capacity,used=STAGE_SLAB[width]
    lines=stage_lines(body)
    def duration(index,prefix,suffix,places=1):
        m=re.fullmatch(re.escape(prefix)+r'((?:0|[1-9][0-9]*)\.[0-9]{'+str(places)+'})'+
                       re.escape(suffix),lines[index])
        require(m,'malformed native stage or duration')
        return int(m[1].replace('.',''))*10**(9-places)
    cards=duration(0,'STAGE ',' s: cards, code and queues ready, weights begin')
    require(lines[1:3]==['experts gate/up packed in tiles of 64 rows (gu64)',
                         'experts down packed in tiles of 64 rows (down64, downsl)'],
            'different expert packing')
    loaded=duration(3,'loaded 68.79 GiB in ',' s')
    for start,offset,note in ((4,0,''),(8,3,' with draft model')):
        for rank in range(3):
            expect=(f'card {rank}{note}: arena {used[offset+rank]/1000:.3f} '
                    f'of {capacity/2**30:.3f} GiB used')
            require(lines[start+rank]==expect,'unexpected local stage allocation')
    buffers=duration(7,'STAGE ',' s: step buffers ready')
    require(lines[11]=='draft weights on the cards: Q8_0 only' and
            lines[16]=='ORDER of the weights: decode, 477 + 477 + 477 places held',
            'changed draft or weight order')
    draft=duration(12,'STAGE ',' s: draft model loaded, if there is one')
    engram=duration(13,'ENGRAM rows of layer 1 in RAM for arms with @ram, 8.30 GiB, ',' s')
    table=duration(14,'STAGE ',' s: table ready')
    packed=duration(15,'q8s weights packed in place in ',' s',3)
    # hy41_engine.cpp uses a common t_open for the four stage samples. The
    # loaded interval is inside [cards,buffers], the table wait is inside
    # [draft,table], and packing precedes the batch clock in native_run.inc.
    # Carry the earliest possible timestamp forward through all four bins.
    half=50_000_000
    require(cards<=buffers<=draft<=table,'reversed native startup times')
    earliest=max(0,cards-half)
    for stamp,nested in ((buffers,loaded),(draft,0),(table,engram)):
        earliest=max(stamp-half,earliest+max(0,nested-half))
        require(earliest<stamp+half,'nested loader duration outside stage')
    earliest+=max(0,packed-500_000)
    require(earliest<=available_ns,'native startup outside monitored child lifetime')
    return dict(earliest_ready_ns=earliest,stage_centers_ns=[cards,buffers,draft,table],
                weights_ns=loaded,engram_ns=engram,q8s_ns=packed,capacity_bytes=capacity,
                used_milli_gib=list(used))

def timeline(body,width,budget):
    """Both elapsed time fields are printed with %.3f from identical samples."""
    decimal=r'((?:0|[1-9][0-9]*)\.[0-9]{3})'
    summary=re.compile(rf'PRIVATE_BATCH slots={width} context=262144 format=0 target_only=1 '
                       rf'prefill_serial=1 common_steps={budget} first_us={decimal} last_us={decimal}')
    step=re.compile(rf'PRIVATE_STEP i=(0|[1-9][0-9]*) slots={width} start_us={decimal} end_us={decimal}')
    records=[s for s in body.splitlines() if s.lstrip().startswith(('PRIVATE_BATCH','PRIVATE_STEP'))]
    require(len(records)==budget+1 and budget>0,'wrong native time record count')
    header=summary.fullmatch(records[0])
    steps=[]
    for i,line in enumerate(records[1:]):
        row=step.fullmatch(line)
        require(row and row[1]==str(i),'noncanonical native step time')
        steps.append((row[2],row[3]))
    require(header and header.groups()==(steps[0][1],steps[-1][1]),
            'noncanonical or inconsistent native batch time')
    return [(int(a.replace('.','')),int(b.replace('.',''))) for a,b in steps]

def cadence(scans,pulses,launch):
    """Earliest possible supervisor poll instants, including after child.wait()."""
    cold=launch['sequence']
    # Unsuccessful pre-launch publications sleep a full 200 ms. The in-child
    # loop sleeps the positive remainder of 150 ms from just before publish.
    # A delayed scan can therefore be less than 150 ms before the next scan.
    # guarded.py subtracts two float monotonic() readings. Budget two ULPs
    # at this uptime per positive sleep, never on the first scan or writes.
    require(0<scans[-1]['end_ns']<2**63,'invalid monotonic clock range')
    rounding=2*math.ceil(math.ulp(scans[-1]['end_ns']/1e9)*1e9)
    for i in range(cold):
        require(scans[i+1]['start_ns']>=pulses[i][1]+200_000_000,'missing cooldown wait')
        require(pulses[i][1]<=scans[0]['start_ns']+120_000_000_000+rounding,
                'expired supervisor cooldown')
    earliest=launch['after_ns']
    for i in range(cold+1,len(pulses)):
        require(scans[i]['start_ns']>=earliest,'missing supervisor iteration wait')
        earliest=max(earliest+150_000_000-rounding,pulses[i][1])
    require(scans[-1]['start_ns']>=earliest,'missing terminal supervisor wait')

def parse(out,stdout,stderr):
    """Only sealed, stock, direct raw trials may use the non-HTTP KFD parser."""
    import canary_slots as probe
    tag=re.fullmatch(r'slots([24])[a-z0-9]{1,14}',out.name)
    require(out.parent==probe.BULK and tag and not out.is_symlink(),'unexpected private run')
    width=int(tag[1])
    striped=width==4
    names=list(probe.CASES)+(['c2177','d2306'] if striped else [])
    stock=probe.assets(probe.BULK,probe.MODEL)
    launch=drain.strict_json((out/'manifest.json').read_bytes())
    mode=f'PRIVATE_MODE slots={width} replicated={int(not striped)} draft_loaded=1 speculation=0 serving=0'
    require(not {'selector','decode_tag','overlay','overlay_sha256','weight_kind'}.intersection(launch)
            and launch.get('stock') is True and launch.get('speculation') is False and
            type(launch.get('budget')) is int and launch['budget']==probe.BUDGET and
            launch.get('cache')=='off' and type(launch.get('width')) is int and launch['width']==width and
            launch.get('slot_order')==names and type(launch.get('context')) is int and
            launch['context']==probe.CONTEXT and launch.get('settings')==probe.settings() and
            launch.get('supervisor')==probe.entrypoint(out.name) and
            launch.get('command')==probe.command(probe.BULK,stock,out,striped=striped,names=names) and
            stdout.count('PRIVATE_MODE')==1 and mode in stdout.splitlines(),
            'not a pinned direct stock trial')
    channels(stdout,stderr,width)
    steps=timeline(stdout,width,probe.BUDGET)
    return _parse_streams(out,stdout,stderr,(width,steps[-1][1]))

def _parse_streams(out,stdout,stderr,trial=None):
    require(not any(marker in stdout or marker in stderr
                    for marker in ('OVERLAY','HY41DECODE','HY41ROUND','--hy41-decode')),
            'nonstock diagnostics in a direct trial')
    require(stdout.endswith('\n') and stderr.endswith('\n') and not any(
            x in stdout for x in ('HY41PULSE','HY41NATIVE','HY41CHILD','hsaco manifest',
            'watcher trip ','peak HBM, junction','thermal pause ','thermal resume ')),
            'mixed or truncated native output')
    a,=re.findall(r'^STRIPED_RAS_START ([1-9][0-9]*)$',stdout,re.M)
    (b,rows),=re.findall(r'^STRIPED_RAS_END ([1-9][0-9]*) ([1-9][0-9]*)$',stdout,re.M)
    require(stdout.count('STRIPED_RAS_START')==stdout.count('STRIPED_RAS_END')==1 and
            stdout.endswith(f'STRIPED_RAS_END {b} {rows}\n') and
            stdout.index('STRIPED_RAS_START')<stdout.index('PRIVATE_MODE')<
            stdout.index('STRIPED_RAS_END'),'missing outer RAS markers')
    first,last,count=map(int,(a,b,rows))
    ras=out/'ras.jsonl'
    summary=stripe_watch.read_log(ras,first,last)
    require(count==summary['samples'] and count>=4,'wrong RAS count')
    scans=[drain.strict_json(line) for line in ras.read_bytes().splitlines()]
    require(len(scans)==count and scans[0]['start_ns']==first,'changed RAS count or start')
    data=stderr.encode()
    child=attest.child_diagnostics(data)
    # The direct CLI loads the same sealed module bytes from the retained
    # read-only pack. Check the original absolute paths before comparing
    # the registration order against the canonical live-loader order.
    base=str(stripe_watch.SUP).encode()+b'/'
    native=b'/srv/dev-bulk/builds/hy41/prod/live/build/engines/hy41/'
    require(data.count(base)==591 and native not in data,'wrong KFD source')
    envelope=data.replace(base,native)
    inventory=attest.raw_stock_modules(envelope,envelope)
    marker=attest.NATIVE.search(data)
    lines=data[:marker.start()].decode().splitlines()
    require(lines[0]=='watcher trip 133 local stop 126','watcher changed')
    peak,=re.findall(r'^peak HBM, junction, VrMem1 raw (\[[0-9, ]+\])$',stderr,re.M)
    peaks=drain.strict_json(peak)
    pulses=[]
    launch=None
    pause=False
    cold=None
    maximum=[0]*3
    paused=0
    switches=[]
    for line in lines[1:-1]:
        if line.startswith('thermal '):
            switches.append(line)
            continue
        if line.startswith('HY41CHILD '):
            m=attest.CHILD.fullmatch(line)
            require(launch is None and m and cold==len(pulses)-1,'misplaced child launch')
            i,s,before,after,pid=map(int,m.groups())
            require(i==cold and s==pulses[i][0] and pulses[i][1]<=before<=after<=s+500000000
                    and pid>1,'child startup clock')
            launch=dict(sequence=i,sample_ns=s,before_ns=before,after_ns=after,pid=pid)
            continue
        m=attest.PULSE.fullmatch(line)
        require(m,'unexpected supervisor output')
        i,s,u,h,j,v,act=map(int,m.groups())
        require(i==len(pulses) and i+1<count and 0<h<72 and 0<j<81 and 0<v<126
                and scans[i]['end_ns']<=s<=u<=scans[i+1]['start_ns'] and u-s<=500000000 and
                u-scans[i]['start_ns']<=750000000 and
                (i==0 or u-pulses[-1][0]<=750000000),'thermal and RAS sequence mismatch')
        old=pause
        if h>=68 or j>=78 or v>=122:pause=True
        elif h<=64 and j<=72 and v<=116:pause=False
        require(int(pause)==act,'wrong thermal action')
        switch='pause' if pause else 'resume'
        require(switches==([f'thermal {switch} {s} {[h,j,v]}'] if pause!=old else []),
                'unbound pause or resume')
        switches.clear()
        if cold is None and h<=56 and v<=116 and not pause:cold=i
        maximum=list(map(max,maximum,[h,j,v]))
        pulses.append((s,u))
        paused+=act
    require(not switches and launch and cold is not None and
            cold+1<len(pulses)==count-1 and
            launch['after_ns']<=scans[cold+1]['start_ns']<=pulses[cold+1][0]
            and 0<=last-pulses[-1][0]<=750000000 and maximum==peaks,
            'incomplete startup or lifetime coverage')
    cadence(scans,pulses,launch)
    if trial is not None:
        require(not re.search(r'(?im)^\s*RAS\b',stdout),'unexpected RAS diagnostic')
        width,last_end_ns=trial
        available=scans[-1]['start_ns']-launch['before_ns']-last_end_ns
        stages(stdout,width,available)
    return dict(ras=summary,ras_sha256=sha(ras),start_ns=first,end_ns=last,frames=len(pulses),
                peaks=peaks,launch=launch,paused_frames=paused,child_diagnostics=child,
                loaded_modules=inventory,stderr_sha256=hashlib.sha256(data).hexdigest(),
                max_gap_ns=max(y[1]-x[0] for x,y in zip(pulses,pulses[1:])))
