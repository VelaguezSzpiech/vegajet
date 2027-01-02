#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""In-memory two-slot recorder regression. No lease, native execution or persisted receipt."""
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import struct
import sys
from unittest.mock import patch

import slots_receipt as s
import slots_run as run
from check_slots_receipt import bracket
from test_canary_slots import interleave
from test_batch_monitor import scans_for,stage_fixture

p=s.probe
R=s.ROOT
BASED_ON='r2633b'
NAME='slots2fixture'
OUT=R/NAME
LOG=s.WORK/'cards'/(NAME+'.log')


def path(suffix):
    return R/(NAME+'.'+suffix)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()


def rows(sequence):
    if sequence and 'seq' in sequence[0]:
        return b''.join(json.dumps(row,sort_keys=True,separators=(',',':')).encode()+b'\n'
                        for row in sequence)
    return b''.join(json.dumps(row).encode()+b'\n' for row in sequence)


def exchange_fixture(control,start,capacity):
    """Relocate genuine control lines by the VA and three slab differences."""
    original=re.search(r'^START address (0x[0-9a-f]+),',control,re.M)[1]
    units=re.search(r'^ROOM card 0: weights [^\n]* MiB of ([0-9]+)\.0 MiB,',control,re.M)[1]
    assert int(units)==27842
    delta=int(start,16)-int(original,16)+3*(capacity-int(units)*2**20)
    lines=[line for line in control.splitlines(True) if line.startswith(
        ('[vegajet::kfd] AllReduce:', '[vegajet::kfd] GPU '))]
    assert len(lines)==4
    return re.sub('0x[0-9a-f]+',lambda m:hex(int(m[0],16)+delta),''.join(lines))


def batch(refs,streams,mono):
    """Translate sample times, synthesize paired publication delays and interleave traces."""
    folder=R/'aftersplit1'
    raw=(folder/'server.log').read_bytes()
    s.require(digest((folder/'live.json').read_bytes())==
              'a46d6e47c657ddcc0b631d0366925974ca4b5441bac8084ab0c8e60a48bcafb0'
              and digest(raw)==s.strict_json((folder/'live.json').read_bytes())['server_sha256'],
              'archived monitor bytes changed')
    att=p.batch_monitor.attest
    _,channel=att.CHANNEL.finditer(raw)
    err=raw[channel.end():channel.end()+int(channel[3])]
    marker=att.NATIVE.search(err)
    prefix=err[:marker.start()].decode()
    native=err[marker.end():].replace((str(R.parent/'prod/live')+'/').encode(),
                                      (str(R/'live6n-readonly')+'/').encode())
    native=native.replace(b'27.188',b'29.369')
    delta=mono+15*s.NS-int(re.search(r'HY41PULSE 0 (\d+)',prefix)[1])
    prefix=re.sub(r'\b\d{12,}\b',lambda m:str(int(m[0])+delta),prefix)
    # aftersplit1 predates the 2 ms paired watcher stabilization step.
    # Preserve sample starts, readings and launch, synthesize publish times
    # satisfying the paired floor, then rebuild the dependent scan history.
    def publish(m):
        return m[1]+str(max(int(m[2])+2_000_000,int(m[3])))
    prefix=re.sub(r'^(HY41PULSE [0-9]+ ([0-9]+) )([0-9]+) ',lambda m:publish(m)+' ',prefix,flags=re.M)
    err=prefix+f'HY41NATIVE {len(native)} {digest(native)}\n'+native.decode()
    scans=scans_for(prefix)
    ticks=[row['start_ns'] for row in scans]
    parts=interleave(refs,streams[0])
    room=(R/'slots/cpu-room-v2c/room.log').read_text()
    controls=(R/BASED_ON/'server.log').read_text()
    body=f'STRIPED_RAS_START {ticks[0]}\n'+parts[0]
    body+=''.join(l for l in room.splitlines(True) if re.match(r'^context |^ROOM card [0-2]: weights |^BOUNDED_ROOM ',l))
    body+=exchange_fixture(controls,re.search(r'START address (0x\w+)',err)[1],s.ROOM_CAP)
    body+=re.search(r'START address (0x\w+)',err)[0]+', context 262144, arena 29.369 GiB\n'
    body+=stage_fixture(R,2)
    body+=''.join(f'ROOM card {i}: {b+p.EXTRA} bytes behind the weights before the prefill\n'
                  for i,b in enumerate((3450465280,3450251776,3440585216)))
    body+=''.join(f'ROOM card {i}: {b+p.EXTRA} bytes taken of the arena\n' for i,b in enumerate(p.BASE))
    # The comparator's independent fixture omits a prefill time budget.
    # The two serial prompt intervals must both fit before the 10 us first step.
    body+=''.join(parts[1:]).replace('prompt_us=100 ','prompt_us=4 ')
    body+='address check: 4917 launches PASS\n'
    body+='address check: of these 123 @walk launches with 16 rows a sending group, 0 with 8, each as its arm asks\n'
    body+=f'STRIPED_RAS_END {ticks[-1]+120000} {len(ticks)}\n'
    return body,err,scans


@contextmanager
def virtual(files,job,out=OUT):
    # Only the synthetic observations, owned drain and stop-file input are
    # virtual. Never write into a real campaign, even on a failed assertion.
    rb,rt,op=Path.read_bytes,Path.read_text,Path.open
    exists=os.path.lexists
    def open_log(q,*args,**kwargs):
        if q in files:
            return BytesIO(files[q])
        return op(q,*args,**kwargs)
    def write_job(q,obj):
        s.require(q==out/'job.json','unexpected fixture write')
        files[q]=encode(obj)
    with patch.object(Path,'read_bytes',lambda q:files[q] if q in files else rb(q)), \
         patch.object(Path,'read_text',lambda q,*a,**k:files[q].decode() if q in files else rt(q,*a,**k)), \
         patch.object(Path,'open',open_log),patch.object(s,'write',write_job), \
         patch.object(s,'drained',return_value=job), \
         patch.object(os.path,'lexists',lambda q:False if q in p.STOP else exists(q)):
        yield


def clock_mutations(files,out,receipt,reject):
    """Both the ten-second wait and the TSV clocks must admit one timer start."""
    saved=files.copy()
    slug=out.name
    hw=R/(slug+'.hw.jsonl')
    submit=R/(slug+'.submit.json')
    frame=R/(slug+'.start.frame')
    card=s.PROJECT/'CARD-LOG.tsv'
    manifest=out/'manifest.json'
    result=out/'result.json'
    frames=[s.strict_json(line) for line in saved[hw].splitlines()]
    clocks=receipt['reservation']
    epoch=clocks['reserved_epoch']
    drain=clocks['drained_epoch']
    def shifted(row,dt):
        return dict(row,monotonic_ns=row['monotonic_ns']+dt,epoch=row['epoch']+dt/s.NS,
                    clock=[x+dt for x in row['clock']])
    def trial(label,reason=''):
        try:
            if reason:
                reject(label,reason)
                return None
            candidate=s.collect(slug)
            s.require(candidate['status']=='BOUNDED_RAW_MATCH',label)
            return candidate['reservation']
        finally:
            files.update(saved)
    # card.sh's printf emits LF. No universal-newline conversion or
    # Unicode splitlines separator may synthesize a complete entry.
    for sep in (b'',b'\r',b'\r\n',b'\v',b'\f',b'\x1c',b'\xc2\x85',b'\xe2\x80\xa8'):
        files[card]=saved[card][:-1]+sep
        trial('IronGate separator '+repr(sep),'invalid IronGate record framing')
    files[card]=saved[card]+saved[card][:-1]
    trial('partial duplicate IronGate launch','missing or duplicate IronGate launch')
    files[card]=b'earlier\tother\tlog\n'+saved[card]+b'later\tother\tlog'
    trial('unrelated independent IronGate rows')
    # The Watch must sample both metadata copies before the outer frame.
    for age in (0,1,1_999_999,2_000_000):
        pre=s.strict_json(saved[submit])
        stamp=frames[0]['monotonic_ns']-age
        files[frame]=b' '.join([*saved[frame].split()[:-1],str(stamp).encode()])+b'\n'
        pre['files']['start.frame']=digest(files[frame])
        files[submit]=encode(pre)
        trial('admission publication '+str(age),
              'stale prequeue thermal sample' if age<2_000_000 else '')
    # First loop sample after submission. A later submission in the same
    # integer grant second must shift the monotonic timer floor by 10 s.
    shift=round((epoch+.85-frames[0]['epoch'])*s.NS)
    changed=[shifted(frames[0],shift),*frames[2:]]
    admission=s.strict_json(saved[submit])
    admission['submitted_ns']+=shift
    first=admission['submitted_ns']+10*s.NS
    limit=frames[-1]['monotonic_ns']-first
    fields=saved[frame].split()
    fields[-1]=str(int(fields[-1])+shift).encode()
    adjusted=b' '.join(fields)+b'\n'
    admission['files']['start.frame']=digest(adjusted)
    for offset,elapsed,deny in ((12.8,60.,False),(12.8,65.1,True),(10.1,60.,True),
                                (12.8,limit/s.NS,False),(12.8,(limit+1)/s.NS,True)):
        files[hw]=rows(changed)
        files[frame]=adjusted
        files[submit]=encode(admission)
        for key in (manifest,result):
            info=s.strict_json(saved[key])
            info['started']=epoch+offset
            if key==result:info['elapsed']=elapsed
            files[key]=encode(info)
        cand=trial(f'shifted submission {offset} / {elapsed}',
                   'child start and elapsed' if deny else '')
        if not deny:
            start,end=cand['child_timer_start_ns']
            s.require(first<=start<=end and
                      (elapsed!=limit/s.NS or start==end==first),'invalid monotonic start intersection')
    # A later logged second need not be the shell end second. When both
    # floor to the drain second, the exact b0 lower bound is known.
    low,high=clocks['offset_ns']
    bound=(drain-63)*s.NS-high
    room=frames[-1]['monotonic_ns']-bound
    for seconds,elapsed,later,deny in (
            (65,64.,False,False),(63,60.,False,False),
            (63,64.,False,True),(63,63.9,False,True),(62,63.,False,True),
            (63,64.2,False,True),(63,63.9,True,False),
            (63,room/s.NS,False,False),(63,(room+1)/s.NS,False,True)):
        tsv=saved[card].decode().rstrip('\n').split('\t')
        tsv[-1]='sec='+str(seconds)
        if later:
            files[hw]=rows(frames[:-1]+[shifted(frames[-1],s.NS)])
            tsv[0]=s.time.strftime('%m-%d %H:%M:%S',s.time.localtime(drain+1))
        files[card]=('\t'.join(tsv)+'\n').encode()
        files[result]=encode(dict(s.strict_json(saved[result]),elapsed=elapsed))
        cand=trial(f'joint clocks {seconds} / {elapsed} / {later}',
                   'IronGate duration or timestamp' if deny else '')
        if not deny:
            start,end=cand['child_timer_start_ns']
            s.require((drain-seconds)*s.NS-high<=start<=end
                      and end+round(elapsed*s.NS)<=(drain+1)*s.NS-low-1
                      and (elapsed!=room/s.NS or start==end==bound)
                      and cand['iron']['logged_epoch']==drain+int(later),
                      'invalid joint IronGate clock bounds')

def native_mutations(files,out,scans,receipt,reject):
    """Regenerate dependent hashes around impossible observations on both widths."""
    clock_mutations(files,out,receipt,reject)
    saved=files.copy()
    stdout=out/'server.log'
    stderr=out/'supervisor.log'
    result=out/'result.json'
    ras=out/'ras.jsonl'
    raw=saved[stdout].decode()
    err=saved[stderr].decode()
    width=receipt['proof']['width']
    monitor=receipt['proof']['monitor']
    launch=monitor['launch']
    i=launch['sequence']+1
    assert scans[i]['start_ns']>launch['after_ns']
    for delta in (0,-1):
        changed=scans.copy()
        changed[i]=dict(scans[i],start_ns=launch['after_ns']+delta)
        files[ras]=rows(changed)
        r=s.strict_json(saved[result])
        if delta:
            r['monitor']['ras_sha256']=digest(files[ras])
            files[result]=encode(r)
            reject('first in-child scan one ns early','incomplete startup or lifetime coverage')
        else:
            r['monitor']=p.batch_monitor.parse(out,raw,err)
            files[result]=encode(r)
            s.require(s.collect(out.name)['status']=='BOUNDED_RAW_MATCH','first scan launch boundary')
        files.update(saved)
    def tamper(label,data,reason='',newerr=err,va=None,ticks=None):
        s.require(data!=raw or newerr!=err or ticks is not None,'empty mutation '+label)
        files[stdout]=data.encode()
        files[stderr]=newerr.encode()
        r=s.strict_json(saved[result])
        r.update(server_sha256=digest(files[stdout]),supervisor_sha256=digest(files[stderr]))
        if ticks is not None:
            files[ras]=rows(ticks)
            r['monitor']['ras_sha256']=digest(files[ras])
            r['monitor']['stderr_sha256']=r['supervisor_sha256']
        if va is not None:
            r['arena'].update(base=hex(va),slide=va>>39)
            # Regenerate the framed child digest and the supervisor claim.
            # Only the address and its dependent fields differ from baseline.
            r['monitor']['child_diagnostics']=p.batch_monitor.attest.child_diagnostics(files[stderr])
            r['monitor']['stderr_sha256']=r['supervisor_sha256']
        files[result]=encode(r)
        if reason is None:
            s.require(s.collect(out.name)['status']=='BOUNDED_RAW_MATCH','coherent zero slide')
        else:reject(label,reason)
        files.update(saved)
    # Rebuild every dependent metadata field after each publication
    # mutation. The general monitor accepts valid paused histories for
    # diagnostics. A short bounded observation must reject every pause.
    def publication(label,stderr=err,ras_data=None,reason='invalid paired watcher publication'):
        files[ras]=saved[ras] if ras_data is None else ras_data
        files[out/'supervisor.log']=stderr.encode()
        r=s.strict_json(saved[result])
        r['monitor']=p.batch_monitor.parse(out,raw,stderr)
        r['supervisor_sha256']=digest(files[out/'supervisor.log'])
        r['peaks_hbm_junction_vrmem1_raw']=r['monitor']['peaks']
        files[result]=encode(r)
        if reason is None:
            s.require(s.collect(out.name)['status']=='BOUNDED_RAW_MATCH',label)
        else:reject(label,reason)
        files.update(saved)
    count=monitor['frames']
    for number in (0,count//2,count-1,None):
        pattern='[0-9]+' if number is None else str(number)
        for ns in (0,1,1_999_999,2_000_000):
            changed=re.sub(r'^(HY41PULSE '+pattern+r' ([0-9]+) )[0-9]+ ',
                           lambda m:m[1]+str(int(m[2])+ns)+' ',err,flags=re.M)
            publication(f'watcher {number} {ns}',changed,
                        reason=None if ns==2_000_000 else 'invalid paired watcher publication')
    publication('padded pulse',err.replace('HY41PULSE 0 ','HY41PULSE 00 ',1))
    records=saved[ras].splitlines(True)
    for position in (0,len(records)//2,len(records)-1):
        for suffix in (b'\r\n',b' \n'):
            altered=records.copy()
            altered[position]=altered[position][:-1]+suffix
            publication(f'RAS position {position} {suffix!r}',ras_data=b''.join(altered),
                        reason='noncanonical inner RAS record')
    history,tail=err.split('HY41NATIVE ')
    for lo,hi in ((1,2),(count//2,count//2+2),(count-1,count)):
        events=[]
        peaks=[0,0,0]
        for line in history.splitlines():
            if line.startswith('HY41PULSE '):
                n,t,u,h,j,v,active=map(int,line.split()[1:])
                assert not active and not (h>=68 or j>=78 or v>=122)
                if lo<=n<hi:v=122
                if n==hi:h,j,v=min(h,64),min(j,72),min(v,116)
                if n==lo or n==hi:
                    tag='pause' if n==lo else 'resume'
                    events.append(f'thermal {tag} {t} {[h,j,v]}')
                line=f'HY41PULSE {n} {t} {u} {h} {j} {v} {int(lo<=n<hi)}'
                peaks=list(map(max,peaks,(h,j,v)))
            if line.startswith('peak HBM,'):line=f'peak HBM, junction, VrMem1 raw {peaks}'
            events.append(line)
        publication(f'paused {lo} through {hi}','\n'.join(events)+'\nHY41NATIVE '+tail,
                    reason='inconclusive bounded probe after thermal pause')
    for line in (r'PRIVATE_RESULT case=[^ ]+ slot=',r'PRIVATE_RESULT [^\n]* prompt=',
                 r'PRIVATE_RESULT [^\n]* count=',r'PRIVATE_RESULT [^\n]* ids=',
                 r'PRIVATE_RESULT [^\n]* ids=[0-9]+,',r'PRIVATE_RESULT [^\n]*,',
                 r'HY41V2 ROW [^\n]* id=',r'HY41V2 ROW [^\n]* r0=[a-f0-9]{8}:',
                 r'HY41V2 SELECT [^\n]* ids=',r'PRIVATE_PREFILL row='):
        tamper('padded native field '+line,re.sub('^('+line+')',r'\g<1>0',raw,count=1,flags=re.M))
    # Recommit falsified server bytes as if an old producer had ignored
    # startup. Both widths must reject them before any output claim.
    for separator in ('\v','\f','\x1c','\x1d','\x1e','\x85','\u2028','\u2029'):
        tamper('native separator '+repr(separator),raw.replace('\ncard ',separator+'card ',1),
               'unexpected native record framing')
    tamper('supervisor separator',raw,'unexpected native record framing',
           newerr=err.replace('\nHY41PULSE ','\vHY41PULSE ',1))
    panel=p.batch_monitor.stage_lines(raw)
    for ordinal,line in enumerate(panel):
        tamper('deleted startup '+str(ordinal),raw.replace(line+'\n','',1),'missing or misplaced startup evidence')
        tamper('duplicate startup '+str(ordinal),raw.replace(line,line+'\n'+line,1),'missing or misplaced startup evidence')
        if line.startswith('card '):
            for field,value in (('arena ','40.000'),(' of ','25.000')):
                altered=re.sub(field+r'[0-9.]+',field+value,line)
                tamper('incorrect stage arena '+field+str(ordinal),raw.replace(line,altered,1),
                       'unexpected local stage allocation')
    for before,after,reason in (
            ('47.6 s: step','10.0 s: step','reversed native startup times'),
            ('49.3 s: table','54.0 s: table','outside monitored child lifetime'),
            ('29.6 s','33.2 s','nested loader duration outside stage'),
            ('0.056 s','5.000 s','outside monitored child lifetime'),
            ('8.30 GiB, 0.0 s','8.30 GiB, 1.0 s','nested loader duration outside stage'),
            ('STRIPED_RAS_END','RAS umc ue: 1\nSTRIPED_RAS_END','unexpected RAS diagnostic'),
            ('STRIPED_RAS_END','foreign error\nSTRIPED_RAS_END',''),
            ('HY41V2 BEGIN','foreign diagnostic\nHY41V2 BEGIN','')):
        tamper('invalid native evidence '+after,raw.replace(before,after,1),reason)
    final='740.000' if width==4 else '1200.000'
    tamper('five seconds after startup',raw.replace('last_us='+final,'last_us=5000000.000')
           .replace('end_us='+final,'end_us=5000000.000'),'outside monitored child lifetime')
    hw=R/(out.name+'.hw.jsonl')
    frames=[s.strict_json(line) for line in saved[hw].splitlines()]
    def shifted(row,dt):
        return dict(row,monotonic_ns=row['monotonic_ns']+dt,epoch=row['epoch']+dt/1e9,
                    clock=[x+dt for x in row['clock']])
    for label,seq,reason in (
            ('pre-submission observation',frames[:1]+[shifted(frames[0],100_000)]+frames[1:],
             'outer observation precedes submission'),
            ('interior 1ms duplicate',frames[:31]+[shifted(frames[30],1_000_000)]+frames[31:],
             'outer observer interval too short for wait'),
            ('mixed error',frames[:-1]+[dict(frames[-1],error='unavailable')],
             'unsuccessful outer observation'),
            ('mixed card error',frames[:-1]+[dict(frames[-1],cards=[dict(a,error='unavailable')
                 for a in frames[-1]['cards']])],'wrong MI50 inventory')):
        files[hw]=rows(seq)
        reject(label,reason)
        files.update(saved)
    files[hw]=saved[hw][:-1]
    reject('unterminated observation','truncated outer observations')
    files.update(saved)
    after=launch['after_ns']
    ticks=scans.copy()
    ticks[i+1]=dict(ticks[i+1],start_ns=after+5_000_000,end_ns=after+5_100_000)
    tamper('next child scan at 5ms',raw,'missing supervisor iteration wait',ticks=ticks)
    split,envelope=err.split('HY41NATIVE ')
    prefix=split.splitlines()
    s.require(i==1 and prefix[2].startswith('HY41CHILD '),'unexpected startup fixture')
    last=int(prefix[-2].split()[3])+1_000_000
    ticks=scans.copy()
    ticks[-1]=dict(ticks[-1],start_ns=last,end_ns=last+100000)
    terminal=re.sub(r'STRIPED_RAS_END [0-9]+ ',f'STRIPED_RAS_END {last+120000} ',raw)
    tamper('terminal before required wait',terminal,'missing terminal supervisor wait',ticks=ticks)
    ticks=scans[:4]
    short=prefix[:3]
    for j in (1,2):
        t=after+j*2_000_000
        ticks[j]=dict(ticks[j],start_ns=t,end_ns=t+100000)
        short.append(f'HY41PULSE {j} {t+200000} {t+300000} '+' '.join(map(str,monitor['peaks']))+' 0')
    ticks[-1]=dict(ticks[-1],start_ns=after+6_000_000,end_ns=after+6_100_000)
    short.append(prefix[-1])
    terminal=re.sub(r'STRIPED_RAS_END [0-9]+ [0-9]+',f'STRIPED_RAS_END {after+6_200_000} 4',raw)
    tamper('two child publications and wait in 6ms',terminal,'missing supervisor iteration wait',
           newerr='\n'.join(short)+'\nHY41NATIVE '+envelope,ticks=ticks)
    for field in ('first_us','last_us','start_us','end_us'):
        tag='batch' if field in ('first_us','last_us') else 'step'
        changed=re.sub(rf'({field}=[0-9]+\.[0-9]+)',r'\g<1>000000000000000001',raw,count=1)
        tamper('overprecise '+field,changed,'native '+tag+' time')
    def move(pattern,before):
        line=re.search('^'+pattern+'.*\n',raw,re.M)[0]
        return raw.replace(line,'',1).replace(before,line+before,1)
    for pattern,before in (
        ('START address','STRIPED_RAS_END'),('START address','BOUNDED_ROOM'),
        ('draft weights on ','HY41V2 BEGIN'),('ORDER of the weights:','PRIVATE_BATCH'),
        ('ROOM card 2: [0-9]+ bytes taken','STRIPED_RAS_END'),
        ('PRIVATE_PREFILL row=1','HY41V2 READER'),
        ('HY41V2 TILE ','HY41V2 SELECT '),('HY41V2 SELECT ','HY41V2 TILE '),
        ('PRIVATE_RESULT','PRIVATE_STEP i=0'),('PRIVATE_RESULT','HY41V2 END'),
        ('PRIVATE_RESULT','address check: '),('address check: [0-9]','HY41V2 BEGIN'),
        ('address check: of these','PRIVATE_RESULT')):
        tamper(pattern+' before '+before,move(pattern,before))
    for pattern in (r'^(?:draft weights on |ORDER of the weights:|ROOM card [0-2]: [0-9]+).*\n',
                    r'^ROOM card [0-2]: [0-9]+ bytes taken.*\n'):
        block=''.join(re.findall(pattern,raw,re.M))
        shifted=re.sub(pattern,'',raw,flags=re.M).replace('STRIPED_RAS_END',block+'STRIPED_RAS_END')
        tamper('late loader block '+pattern,shifted)
    if width==4:
        tamper('release before walk',move('STRIPED_RELEASE','address check: of these'))
        tamper('post-release walk',move('address check: of these','STRIPED_RAS_END'))
    else:
        for record in ('STRIPED_BO slot=2 layer=0 owner=2 bytes=1','STRIPED_TAKEN rank=0 local=1',
                       'STRIPED_RELEASE count=36','STRIPED_RAS_X invalid'):
            tamper('stray '+record,raw.replace('STRIPED_RAS_END',record+'\nSTRIPED_RAS_END'),
                   'unexpected striped evidence')
    for record in ('START address 0x200000, context 128, arena 1.000 GiB',
                   '[vegajet::kfd] START address 0x200000 slide=0 arena=1.000 GiB',
                   'START address invalid','   START address invalid'):
        tamper('extra START '+record,raw.replace('START address',record+'\nSTART address',1),
               'missing or misplaced START')
    match=re.search(r'START address (0x[0-9a-f]+) slide=([0-9]+)',err)
    capacity=receipt['proof']['slab']['capacity_bytes']
    startup=[l for l in raw.splitlines() if l.startswith('[vegajet::kfd]')]
    s.require(len(startup)==4,'unrepresentative native fixture')
    for line in startup:
        tamper('missing '+line[:28],raw.replace(line+'\n','',1))
        tamper('duplicate '+line[:28],raw.replace(line,line+'\n'+line,1))
        for addr in re.findall('0x[0-9a-f]+',line):
            tamper('shifted P2P or queue '+addr,raw.replace(addr,hex(int(addr,16)+2**21),1),
                   'unexpected P2P mailbox or kernarg ring')
    tamper('fallback mode',raw.replace('VJ_VRAM_KERNARG=uc','VJ_VRAM_KERNARG=nc',1),
           'unexpected P2P mailbox or kernarg ring')
    tamper('ring before mailbox',move(r'\[vegajet::kfd\] GPU 1','[vegajet::kfd] AllReduce'),
           'unexpected P2P mailbox or kernarg ring')
    tamper('late P2P',move(r'\[vegajet::kfd\] AllReduce','HY41V2 BEGIN'),
           'unexpected P2P mailbox or kernarg ring')
    top=2**64-3*capacity
    mib=2**20
    # Vary remaining space after three slabs, including the precise 2 MiB
    # counterexamples and a four-way case that fits only unaligned BOs.
    impossible={top-2*mib:'VA overflow in staging',
                top-64*mib:'VA overflow in mailbox payload',
                top-26*mib:'VA overflow in mailbox payload',
                top-88*mib:'VA overflow in mailbox payload',
                top-90*mib:'VA overflow in AQL packets',
                top-212*mib:'VA overflow in kernarg ring',
                2**47-3*capacity-190*mib:'unmappable TP3 queue address'}
    if width==4:
        impossible[top-(220+5310)*mib]='VA overflow in striped public BO'
    for va in (0x200000,2**68,top,0x1000000000+1,0x1000000000,*impossible):
        updated=err.replace(match[0],f'START address {va:#x} slide={va>>39}')
        prefix,payload=updated.split('HY41NATIVE ')
        payload=payload.partition('\n')[2]
        updated=prefix+f'HY41NATIVE {len(payload.encode())} {digest(payload.encode())}\n'+payload
        reason='missing or misplaced START' if va>=2**64 else 'impossible native or KFD arena start'
        if va==0x1000000000:reason='unexpected P2P mailbox or kernarg ring'
        wrong=raw.replace(match[1],hex(va))
        tamper('joint VA '+hex(va),wrong,impossible.get(va,reason),updated,va)
        if va==0x1000000000:
            control=(R/BASED_ON/'server.log').read_text()
            start=''.join(line+'\n' for line in startup)
            corrected=wrong.replace(start,exchange_fixture(control,hex(va),capacity),1)
            s.require(corrected!=wrong,'failed to relocate whole startup')
            tamper('coherent slide zero',corrected,None,updated,va)


def main():
    job=s.strict_json((R/'slots-control-ledger.json').read_bytes())[BASED_ON]['job']
    job.update(purpose='hy41-prod-'+NAME,description=s.DESCRIPTION,session=s.DESCRIPTION)
    old=(s.WORK/'cards'/(BASED_ON+'.log')).read_text()
    outer=s.strict_json(old.split('\npeak HBM,')[0])
    grant=encode(outer)
    before=R/(BASED_ON+'.hw.jsonl')
    frames=[bracket(s.strict_json(line)) for line in before.read_bytes().splitlines()]
    t=frames[0]['monotonic_ns']
    paths,kernels=p.preflight(R,s.MODEL)
    refs,streams,_=p.controls(R,kernels)
    controls={n:p.boundary_bits(x[0]) for n,x in refs.items()}
    head=('CPU controls '+json.dumps(controls)+'\n').encode()
    peak='peak memory C [62, 61, 64] junction C [76, 74, 75]'
    tail=(f'OBSERVED_MATCH {OUT}/result.json \n{peak}\nHW no samples\n').encode()
    line=f'12-29 13:52:51\tprod\t{NAME}\tcards=0,1,2\trc=0\t8c872fe2\t{peak}\t{LOG}\tsec=65\n'
    files={LOG:head+grant+tail,s.PROJECT/'CARD-LOG.tsv':line.encode(),s.INBOX:b''}
    for key in ('rc','prequeue.json','start.frame'):
        files[path(key)]=(R/(BASED_ON+'.'+key)).read_bytes()
    check=f'note: {OUT} does not exist yet\nCHECKS PASS\n'.encode()
    files[path('check')]=check
    files[path('hw.jsonl')]=rows(frames)
    def card_tail():
        return b''.join(l[:400]+b'\n' for l in files[LOG].splitlines()[-60:])+f'rc=0 log={LOG}\n'.encode()
    files[path('queue')]=check+card_tail()
    program=[sys.executable,'-I','-B',str(run.PAYLOAD),'--root',str(R),'--model',str(s.MODEL),
             '--out',str(OUT),'--timeout','145']
    command=['vj','run','hy41','prod',NAME,'-c','0,1,2','-t','180','-m','exact','-d',
             'Checks two independent raw sequences against separate serial results while monitoring all three cards',
             '--',*program]
    route=dict(command=command,check_command=['vj','check','hy41','-c','0,1,2','--',*program],
               check_rc=0,cwd=str(s.PROJECT/'prod/work'),sources=run.source_ids())
    files[path('cmd')]=encode(route)
    def submit():
        checks={k:digest(files[path(k)]) for k in ('cmd','prequeue.json','start.frame','check')}
        files[path('submit.json')]=encode(dict(submitted_ns=t+1_000_000,files=checks))
    submit()
    body,err,scans=batch(refs,streams,t)
    files[OUT/'ras.jsonl']=rows(scans)
    files[OUT/'supervisor.log']=err.encode()
    for name,n in p.CASES.items():
        files[OUT/(name+'.ids')]=struct.pack(f'<{n}I',*p.boundary(n))
    init=dict(verdict='FAILED',device_certification=False,outer_drain_verified=False,provisional=True,
              stock=True,speculation=False,cache='off',context=p.CONTEXT,settings=p.settings(),timeout=145,
              prompt_sha256={k:digest(files[OUT/(k+'.ids')]) for k in p.CASES},slot_order=list(p.CASES),
              width=2,budget=12,job=job['id'],command=p.command(R,paths,OUT),pins=p.PINS,
              started=frames[0]['epoch']+13,modules=p.sources(),supervisor=p.entrypoint(NAME))
    files[OUT/'manifest.json']=encode(init)
    broken=[]
    def reject(label,reason):
        try:
            s.collect(NAME)
        except (ValueError,TypeError,KeyError) as exc:
            s.require(reason in str(exc),f'{label}: wrong failure {exc}')
            broken.append(label)
            return
        raise AssertionError('accepted '+label)

    with virtual(files,job):
        # The producer still hashes all supplied bytes, including any wrong
        # inner grant. The collector must check semantics independently.
        def stage(prefix):
            stdout=prefix.decode()+body
            files[OUT/'server.log']=stdout.encode()
            mon=p.batch_monitor.parse(OUT,stdout,err)
            result=dict(init,verdict='OBSERVED_MATCH',exit=0,server_exit=0,monitor=mon,elapsed=60.0,
                        arena=p.arena(stdout+err,p.EXTRA),server_sha256=digest(stdout.encode()),
                        supervisor_sha256=digest(err.encode()),peaks_hbm_junction_vrmem1_raw=mon['peaks'])
            s.require(p.audit_batch((stdout+err).splitlines(True),refs,streams,result),'fixture comparisons')
            files[OUT/'result.json']=encode(result)
        stage(grant)
        receipt=s.collect(NAME)
        s.require(receipt['status']=='BOUNDED_RAW_MATCH' and receipt['proof']['observations']['completed_rows']==24
                  and receipt['outer_grant']==receipt['proof']['inner_grant']==outer['job']
                  and receipt['performance_claim'] is False,'fixture baseline')
        print('CPU fixture only,',receipt['proof']['monitor']['frames'],'synthetic paired publications,',
              len(scans),'synthetic scans. No measured batch or persisted receipt.')
        pristine=files.copy()
        native_mutations(files,OUT,scans,receipt,reject)
        queue=files[path('queue')]
        notice=(R/(BASED_ON+'.queue')).read_bytes().splitlines(True)[2]
        files[path('queue')]=check+notice+card_tail()
        s.require(s.collect(NAME)['status']=='BOUNDED_RAW_MATCH','historical git diagnostic')
        files.update(pristine)
        for label,corrupt in (
                ('no tail',check+f'rc=0 log={LOG}\n'.encode()),
                ('foreign tail grant',queue.replace(job['id'].encode(),b'0'*32)),
                ('drift in tail',queue.replace(b'OBSERVED_MATCH',b'HOLD_DRIFT')),
                ('uncut controls',check+files[LOG]+f'rc=0 log={LOG}\n'.encode()),
                ('trailing error',queue+b'HOLD_DRIFT\n'),('duplicate notice',check+notice+notice+card_tail())):
            s.require(corrupt!=queue,'empty queue mutation')
            files[path('queue')]=corrupt
            reject(label,'project route not confirmed')
            files.update(pristine)
        files[LOG]+=b'HOLD_DRIFT\n'
        files[path('queue')]=check+card_tail()
        reject('same drift in both logs','unexpected project result')
        files.update(pristine)
        files[s.PROJECT/'CARD-LOG.tsv']=line.replace('62, 61','62, 62').encode()
        reject('different IronGate peaks','no matching IronGate')
        files.update(pristine)
        for field in ('sec=1','sec=85','sec=0','sec=65\textra'):
            files[s.PROJECT/'CARD-LOG.tsv']=line.replace('sec=65',field).encode()
            reject('IronGate duration '+field,'IronGate')
            files.update(pristine)
        files[s.PROJECT/'CARD-LOG.tsv']=line.replace('13:52:51','13:50:51').encode()
        reject('wrong IronGate timestamp','IronGate')
        files.update(pristine)
        summary=''.join(
            f"HW card {i} before: sclk 1725 mclk 1140 cap 200 W TMem 55 C | sclk seen ['1606', '1725'] "
            "mclk seen ['1140'] cap seen ['200'] TMem max 61 | after: sclk 1606 mclk 1140 cap 200 W TMem 57 C\n"
            for i in range(3)).encode()
        for original,bad in ((b'',b''),(b'200',b'250'),(b'61 |',b'89 |'),(b'55 C',b'62 C'),
                             (b'1140',b'1139'),(b'1606',b'1800'),(b"['200']",b"['200', '250']")):
            files[LOG]=pristine[LOG].replace(b'HW no samples\n',summary.replace(original,bad))
            files[path('queue')]=check+card_tail()
            if original:reject('supplemental '+str(bad),'supplemental')
            else:s.require(s.collect(NAME)['status']=='BOUNDED_RAW_MATCH','safe HW summary')
            files.update(pristine)
        q=OUT/'result.json'
        for field,value in (('overlay',True),('decode_tag','D02'),('weight_kind','other'),
                            ('quality_claim',True),('warnings',[])):
            files[q]=encode(dict(s.strict_json(pristine[q]),**{field:value}))
            reject('contradictory result '+field,'unexpected bounded result fields')
            files.update(pristine)
        baseline=body
        def reseal(payload):
            data=grant+payload.encode()
            files[OUT/'server.log']=data
            files[q]=encode(dict(s.strict_json(pristine[q]),server_sha256=digest(data)))
        startup=receipt['proof']['native_time']['startup']
        s.require(startup['earliest_ready_ns']==49_305_500_000 and
                  startup['capacity_bytes']==s.ROOM_CAP,'unexpected startup proof')
        upper=scans[-1]['start_ns']-receipt['proof']['monitor']['launch']['before_ns']-startup['earliest_ready_ns']
        for delta in (-1,0,1,110000):
            duration=upper+delta
            stamp=f'{duration//1000}.{duration%1000:03d}'
            body=baseline.replace('last_us=1200.000','last_us='+stamp).replace('end_us=1200.000','end_us='+stamp)
            if delta>0:reseal(body)
            else:stage(grant)
            if delta>0:reject('end after terminal scan start '+str(delta),'outside monitored child lifetime')
            else:s.require(s.collect(NAME)['status']=='BOUNDED_RAW_MATCH','valid final native offset')
            files.update(pristine)
        for old,new,reason in (
                ('4917 launches PASS','1 launches PASS','wrong native address checks'),
                ('4917 launches PASS','4916 launches PASS','wrong native address checks'),
                ('4917 launches PASS','4918 launches PASS','wrong native address checks'),
                ('123 @walk','122 @walk','wrong native address checks'),
                ('123 @walk','124 @walk','wrong native address checks'),
                ('0 with 8','1 with 8','wrong native address checks'),
                ('packed cache q8','packed cache q5','room plan drift'),
                ('context 262144:','context 1048576:','room plan drift'),
                ('arena 29.37 GiB','arena 10.00 GiB','room plan drift'),
                ('ROOM card 0: weights','context 2: wrong\nROOM card 0: weights','room plan drift'),
                ('bytes behind the weights','bytes not tracked','room plan drift'),
                ('ORDER of the weights:','draft weights on the cards: BF16\nORDER of the weights:','misplaced startup evidence')):
            body=baseline.replace(old,new)
            s.require(body!=baseline,'empty native plan mutation')
            if old.startswith('ORDER'):reseal(body)
            else:stage(grant)
            reject('native plan '+new,reason)
            files.update(pristine)
        for label,bad in (
                ('steps exceed grant',baseline.replace('last_us=1200.000','last_us=999999999.000')
                    .replace('end_us=1200.000','end_us=999999999.000')),
                ('step inside grant outside child',baseline.replace('last_us=1200.000','last_us=54000000.000')
                    .replace('end_us=1200.000','end_us=54000000.000')),
                ('missing prefill time',baseline.replace('prompt_us=4 ','prompt_us=0 ')),
                ('prefill overlaps step',baseline.replace('prompt_us=4 ','prompt_us=100 '))):
            s.require(bad!=baseline,'empty timeline mutation')
            body=bad
            reseal(body)
            # The exact native record form rejects zero prompt_us first.
            reason=('unexpected native prefill record' if label=='missing prefill time' else
                    'outside monitored child lifetime')
            reject(label,reason)
            files.update(pristine)
        previous=err
        for number in ('10.000','29.366','29.370','99.999'):
            body=baseline.replace('arena 29.369 GiB',f'arena {number} GiB')
            err=previous.replace('arena=29.369 GiB',f'arena={number} GiB')
            s.require(body!=baseline and err!=previous,'empty arena mutation')
            prefix,native=err.split('HY41NATIVE ')
            native=native.partition('\n')[2]
            err=prefix+f'HY41NATIVE {len(native)} {digest(native.encode())}\n'+native
            files[OUT/'supervisor.log']=err.encode()
            stage(grant)
            reject('wrong request '+number,'incompatible with the private slab')
            files.update(pristine)
        body,err=baseline,previous
        for field,value in (('command',init['command']+['--overlay']),('selector','D02'),
                            ('overlay',True),('stock',False),('width',4),('context',1048576),
                            ('speculation',True),('budget',24),('settings',{})):
            files[OUT/'manifest.json']=encode(dict(init,**{field:value}))
            try:
                p.batch_monitor.parse(OUT,files[OUT/'server.log'].decode(),err)
            except ValueError as exc:
                s.require('not a pinned direct stock trial' in str(exc),'wrong launch rejection')
                broken.append('direct stock launch '+field)
            else:
                raise AssertionError('accepted direct '+field)
            files.update(pristine)
        for label,record,reason in (
            ('empty command',{},'unrecognized command'),
            ('short timeout',dict(route,command=command[:-1]+['120']),'unrecognized command'),
            ('different job',dict(route,command=command[:4]+['slots2other']+command[5:]),'unrecognized command'),
            ('missing check',dict(route,check_command=[]),'unrecognized command'),
            ('different check',dict(route,check_command=route['check_command']+['--stock']),'unrecognized command'),
            ('false check rc',dict(route,check_rc=False),'unrecognized command'),
            ('wrong cwd',dict(route,cwd=str(R)),'unrecognized command'),
            ('wrong sources',dict(route,sources={**route['sources'],str(run.PROOF):'0'*64}),'unrecognized command')):
            files[path('cmd')]=encode(record)
            submit()
            reject(label,reason)
        files.update(pristine)
        for label,wrong in (('absent',b''),('partial',b'CHECKS PASS\n'),('extra',check+check),
                            ('wrong target',check.replace(NAME.encode(),b'slots2other')),
                            ('failed',check.replace(b'PASS',b'FAIL'))):
            files[path('check')]=wrong
            submit()
            reject(label+' check','wrong vj check transcript')
        files.update(pristine)
        files[path('queue')]=b'CHECKS PASS\n'
        reject('missing IronGate launch','project route not confirmed')
        files.update(pristine)
        for where in ('inner','outer'):
            for label,corrupt,reason in (
                ('missing',b'','missing or misplaced verification'),
                ('duplicate',grant+grant,'second or truncated verification'),
                ('duplicate field',grant.replace(b'"mask": 7',b'"mask": 1, "mask": 7'),'duplicate'),
                ('trailing garbage',grant[:-1]+b' garbage\n','malformed verification'),
                ('foreign job',grant.replace(job['id'].encode(),b'0'*32),'wrong job on the card side'),
                ('wrong clock',grant.replace(b'1140',b'1139'),'wrong job on the card side')):
                s.require(corrupt!=grant,'empty mutation')
                if where=='inner':
                    stage(corrupt)
                else:
                    files[LOG]=head+corrupt+tail
                reject(where+' '+label,reason)
                files.update(pristine)
        record=dict(outer['job'],changed=job['created']+1)
        stage(encode(dict(job=record)))
        reject('different inner reservation time','inner grant does not match')
        files.update(pristine)
        for k,v,reason in (('started',frames[0]['epoch']+24,'child start and elapsed'),
                           ('elapsed',8.0,'child start and elapsed'),
                           ('elapsed',146.0,'invalid bounded child timer'),
                           ('width',4,'incomplete bounded run'),
                           ('settings',dict(init['settings'],HY41_TRACE_COMMITTED='1'),'incomplete bounded run'),
                           ('command',init['command']+['--profile'],'incomplete bounded run')):
            for side in ('manifest.json','result.json'):
                if k=='elapsed' and side=='manifest.json':
                    continue
                q=OUT/side
                files[q]=encode(dict(s.strict_json(files[q]),**{k:v}))
            reject('changed '+k,reason)
            files.update(pristine)
        saved=job['changed']
        job['changed']=job['created']+16
        reject('one-field early drain','batch not wholly inside the reserved interval')
        job['changed']=saved
        files.update(pristine)
        s.require(s.same(receipt,s.collect(NAME)),'recorder instability')
    print('PASS',len(broken),'rejected virtual receipts, including both grants, command, precheck, clock and early drain')


if __name__=='__main__':
    main()
