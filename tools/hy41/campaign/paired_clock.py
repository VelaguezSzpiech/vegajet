#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Timing witnesses for the paired watcher. No device or queue access.

The guard takes its time stamp before sleeping for 2 ms and reading the
stable pair. Per-loop sleep is based on the time *before* interlocks.
These two time stamps can differ. The intersection used below is necessary
for a possible schedule. It does not measure when individual kernels stall.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import live
from live import require,sha,attest
from drain import strict_json
from transcript import admission_frame,same

MIN=2_000_000
PERIOD=150_000_000

def verify_prefill(start,submitted,frame):
    sample=admission_frame(frame)
    require(type(start) is type(submitted) is int and
            sample+MIN<=start<=submitted<=sample+750_000_000,
            'impossible paired prequeue acquisition')
    return start-sample

def cadence(rows,launch):
    require(type(launch) is dict and type(launch.get('sequence')) is int
            and 0<=launch['sequence']<len(rows)-1,'missing or late child')
    k=launch['sequence']
    lower=0
    for i,(t,end,*_) in enumerate(rows):
        require(type(t) is type(end) is int and 0<t and MIN<=end-t<=500_000_000,
                'impossible paired pulse duration')
        if i:
            prev,done=rows[i-1][:2]
            require(done<t and end<=prev+750_000_000,'overlap or publication gap')
            if i<=k:
                require(done+200_000_000<=t,'impossible prelaunch cooldown')
            elif i==k+1:
                lower=launch['after_ns']
                require(launch['sample_ns']==prev and
                        done<=launch['before_ns']<=lower<=prev+500_000_000,
                        'unbound native start')
            else:
                lower=max(done,lower+PERIOD)
            require(lower<=t,'impossible pulse polling cadence')

def parse(stderr,launch):
    marker,=attest.NATIVE.finditer(stderr)
    first=stderr[:marker.start()]
    require(first.endswith(b'\n') and b'\r' not in first,'bad paired framing')
    lines=first[:-1].decode('ascii').split('\n')
    require(lines[0]=='watcher trip 133 local stop 126','changed guard policy')
    rows=[]
    paused=launched=False
    transitions=[]
    pos=1
    while pos<len(lines)-1:
        if lines[pos].startswith('HY41CHILD'):
            require(not launched and len(rows)==launch['sequence']+1 and
                    lines[pos]=='HY41CHILD '+' '.join(str(launch[x]) for x in
                    ('sequence','sample_ns','before_ns','after_ns','pid')),'misplaced child')
            launched=True
            pos+=1
            continue
        change=None
        if lines[pos].startswith('thermal '):
            change=lines[pos]
            pos+=1
        m=attest.PULSE.fullmatch(lines[pos])
        require(m,'unexpected supervisor record')
        seq,t,end,h,j,v,state=map(int,m.groups())
        require(seq==len(rows) and lines[pos]=='HY41PULSE '+' '.join(
                map(str,(seq,t,end,h,j,v,state))) and
                0<h<72 and 0<j<81 and 0<v<126,'invalid supervisor sample')
        action=paused
        if h>=68 or j>=78 or v>=122:action=True
        elif h<=64 and j<=72 and v<=116:action=False
        if action!=paused:
            expected=f'thermal {"pause" if action else "resume"} {t} {[h, j, v]}'
            transitions.append((t+MIN,end))
        else:expected=None
        require(int(action)==state and change==expected,'unbound hysteresis event')
        paused=action
        if not launched:
            cool=h<=56 and v<=116 and not action
            require(cool==(seq==launch['sequence']),'wrong launch sample')
        rows.append((t,end,h,j,v,state))
        pos+=1
    require(launched and pos==len(lines)-1 and rows and
            lines[-1]=='peak HBM, junction, VrMem1 raw '+
            str([max(r[i] for r in rows) for i in (2,3,4)]),'bad supervisor footer')
    cadence(rows,launch)
    if paused:
        # Truncate the final interval at the last publication. Never infer
        # a later resume or extrapolate the duration after monitoring ends.
        transitions.append((rows[-1][1],rows[-1][1]))
    spans=[(a,b,c,d) for (a,b),(c,d) in zip(transitions[::2],transitions[1::2],strict=True)]
    return rows,spans,paused

def bounds(spans,a,b):
    require(type(a) is type(b) is int and 0<a<=b,'invalid query interval')
    def length(left,right):return max(0,min(b,right)-max(a,left))
    return [sum(length(s[i],s[j]) for s in spans) for i,j in ((1,2),(0,3))]

def witness(r,log,frame):
    require(r['guard_sha256']==attest.PAIRED_GUARD and not r.get('error')
            and r['drained'] is True and type(r['server_rc']) is int and r['server_rc']==0,
            'not a complete paired lease')
    dt=verify_prefill(r['client_started_ns'],r['submitted_ns'],frame)
    data=log.encode()
    _,m=attest.CHANNEL.finditer(data)
    stderr=data[m.end():m.end()+int(m[3])]
    tail=data[m.end()+len(stderr):]
    require(tail.startswith(b'HY41 final ') and tail.endswith(b'\n')
            and tail.count(b'\n')==1 and
            tail[11:-1]==json.dumps(strict_json(tail[11:-1]),allow_nan=False).encode(),
            'foreign bytes after observer channels')
    require(m[2]==b'stderr' and hashlib.sha256(stderr).hexdigest()==m[4].decode(),
            'changed observer bytes')
    rows,spans,paused=parse(stderr,r['child_launch'])
    pulses=r['pulses']
    require(same([len(rows),sum(x[-1] for x in rows),rows[0][0],rows[-1][0]],
             [pulses['count'],pulses['pause_frames'],pulses['first'],pulses['last']]),
            'pulse summary changed')
    return dict(job=r['job'],pulses=len(rows),start_bound_ns=dt,
                min_publish_ns=min(e-t for t,e,*_ in rows),
                max_publish_ns=max(e-t for t,e,*_ in rows),
                paused_at_end=paused,intervals=spans,
                pause_coverage_ns=bounds(spans,rows[0][0],rows[-1][1]),
                request_coverage_ns=[bounds(spans,round(x['start']*1e9),
                    round((x['start']+x['wall'])*1e9)) if 'start' in x and 'wall' in x else None
                    for x in r['attempts']])

def regrade(root,name):
    require(re.fullmatch('[a-zA-Z0-9_-]+',name),'bad job name')
    path=root/name
    receipt=(root/(name+'.receipt.sha256')).read_text().splitlines()
    pin=sha(path/'live.json')
    require(len(receipt)==3 and receipt[0]==f'{pin}  {name}/live.json','bad independent seal')
    r=strict_json((path/'live.json').read_bytes())
    for i,key in enumerate(('hardware','stderr'),1):
        p=root.parent/'prod'/f'{key}.{r["job"]}.log'
        require(receipt[i]==f'{sha(p)}  {p}' and
                receipt[i][:64]==r['observer_channels'][key]['sha256'],'external observer mismatch')
    frame=(path/'ready.frame').read_bytes()
    log=(path/'server.log').read_bytes()
    for data,k in ((frame,'ready.frame'),(log,'server.log')):
        require(hashlib.sha256(data).hexdigest()==r['evidence_sha256'][k],'changed evidence '+k)
    copy=dict(r)
    attest.telemetry(copy,log.decode())
    require(same(copy,r),'changed thermal record')
    result=witness(r,log.decode(),frame)
    require(sha(path/'live.json')==pin,'changed receipt')
    return dict(live_sha256=pin,**result)

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('root',type=Path)
    p.add_argument('names',nargs='+')
    a=p.parse_args()
    require(len(set(a.names))==len(a.names),'duplicate control job')
    print(json.dumps({n:regrade(a.root,n) for n in a.names},allow_nan=False,indent=2))
