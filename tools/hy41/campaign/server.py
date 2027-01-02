#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Foreground HY41 HTTP service. Never requests a lease or runs a client."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time

HOME = Path(__file__).resolve().parent
PROJECT = Path('/srv/dev/projects/hy41-flash')
BUILD = HOME / 'build/engines/hy41'
sys.path.insert(0,str(HOME))
import telemetry

def files():
    data=json.loads((HOME/'assets.json').read_text())
    for item in data['files']:
        p=Path(item['file'])
        st=p.stat()
        if [st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_dev,st.st_ino] != item['stat']:
            raise RuntimeError(f'pinned asset changed since digest verification {p}')
    subprocess.run([sys.executable,'-IB',BUILD/'resolve.py',data['model']],check=True)
    return data['model']

def check_cards(before,current):
    if (not telemetry.clean(current) or
        any(a['uid']!=b['uid'] or a['errors']!=b['errors'] for a,b in zip(before['cards'],current['cards'],strict=True))):
        raise RuntimeError('MI50 inventory or memory error counters changed')
    if any(os.path.lexists(PROJECT / p) for p in ('CARDS_DOWN','prod/work/NO-CARDS')):
        raise RuntimeError('project stop flag set')

def channel(job,name):
    """Keep independent streams separate until all child writers have exited."""
    if not re.fullmatch('[a-f0-9]{32}',job) or name not in ('hardware','stderr'):
        raise ValueError('invalid observer channel')
    return open(HOME.parent/f'{name}.{job}.log','x+b',buffering=0,
                opener=lambda path,flags:os.open(path,flags|os.O_NOFOLLOW|os.O_APPEND,0o600))

def attach(job,name,source,sink):
    # Native stdout includes libc-buffered TILE and SELECT rows. A single
    # printf can span kernel writes. Never share that descriptor with a
    # periodic logger. Preserve both original files and the complete bytes
    # in the terminal record, including messages on failure.
    count=source.seek(0,os.SEEK_END)
    if not 0<count<=128<<20:
        raise ValueError('empty or oversized observer channel')
    source.seek(0)
    data=source.read(count)
    if len(data)!=count or not data.endswith(b'\n') or source.read(1):
        raise ValueError('partial or changing observer channel')
    digest=hashlib.sha256(data).hexdigest()
    line=f'HY41 channel {job} {name} {count} {digest}\n'.encode()
    if sink.write(line)!=len(line) or sink.write(data)!=count:
        raise OSError('incomplete observer transcript')
    sink.flush()

def serve(args,model):
    if not os.getenv('GPUQ_JOB_ID') or os.getenv('GPUQ_CARDS')!='0,1,2':
        raise RuntimeError('use card.sh live with a TP3 reservation')
    job=os.environ['GPUQ_JOB_ID']
    if not re.fullmatch('[a-f0-9]{32}',job) or not os.getuid():
        raise RuntimeError('invalid job identity')
    stop=HOME/('shutdown.'+job)
    if os.path.lexists(stop):raise RuntimeError('shutdown already requested')
    subprocess.run(['gpuq','verify'],check=True,timeout=5)
    env={k:v for k,v in os.environ.items() if not k.startswith(
         ('VJ_','HY41_','VEGAJET_','LD_PRELOAD','PYTHONPATH','PYTHONHOME')) or k=='VJ_GPU_DEVICES'}
    env.update(VEGAJET_HOME=str(HOME),PYTHONDONTWRITEBYTECODE='1',GUARD_JUNCTION='81',GUARD_MEM='72')
    cmd=[sys.executable,'-IB',str(HOME/'vegajet-run'),'serve','hy41','--model',model,
         '--port',str(args.port),'--ctx',str(args.ctx)]
    if args.stock:cmd.append('--stock')
    if args.trace_committed:cmd+=['--trace-committed',str(args.trace_committed)]
    if args.reset_far_padding:cmd.append('--reset-far-padding')
    if args.prefix_ram:cmd.append('--prefix-ram')
    if args.g_replay:cmd+=['--session-mib','768','--session-slots','8']
    if args.hy41_decode:cmd+=['--hy41-decode',args.hy41_decode]
    with channel(job,'hardware') as samples, channel(job,'stderr') as errors:
        return supervise(job,cmd,env,stop,samples,errors)

def supervise(job,cmd,env,stop,samples,errors):
    first=telemetry.read()
    check_cards(first,first)
    print('HY41 live',json.dumps(dict(job=os.environ['GPUQ_JOB_ID'],command=cmd,
           host=(HOME/'COMMIT').read_text().strip(),initial=first,channels=1)),flush=True)
    signals=[]
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,lambda s,_: signals.append(s))
    if signals:return 75
    p=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stderr=errors)
    sent=None
    try:
        while p.poll() is None:
            current=telemetry.read()
            check_cards(first,current)
            line=('HY41 hardware '+json.dumps(current,allow_nan=False)+'\n').encode()
            if samples.write(line)!=len(line):
                raise OSError('incomplete observer record')
            if (signals or os.path.lexists(stop)) and sent is None:
                print('HY41 shutdown',job,'signal' if signals else 'requested',flush=True)
                p.terminate()
                sent=time.monotonic()
            if sent is not None and time.monotonic()-sent > 6:
                raise RuntimeError('supervisor did not drain on shutdown')
            try:p.wait(timeout=1)
            except subprocess.TimeoutExpired:pass
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=6)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=2)
        final=telemetry.read()
        check_cards(first,final)
        sys.stdout.flush()
        attach(job,'hardware',samples,sys.stdout.buffer)
        attach(job,'stderr',errors,sys.stdout.buffer)
        print('HY41 final',json.dumps(final),flush=True)
    return p.returncode

def main():
    if sys.argv[1:]==['check']:
        files()
        print('OK sealed pack and pinned models')
        return 0
    q=argparse.ArgumentParser(allow_abbrev=False)
    q.add_argument('port',type=int)
    q.add_argument('ctx',type=int,choices=(262144,524288,1048576))
    q.add_argument('--stock',action='store_true')
    q.add_argument('--trace-committed',type=int,choices=(1,2))
    q.add_argument('--reset-far-padding',action='store_true')
    q.add_argument('--prefix-ram',action='store_true')
    q.add_argument('--g-replay',action='store_true')
    q.add_argument('--hy41-decode',choices=('control','D01','D02','D01_D02'))
    a=q.parse_args()
    if not 1024<=a.port<=65535:q.error('invalid port')
    if bool(a.hy41_decode)!=(BUILD/'decode-trial').is_file():
        q.error('trial request must match the staged build')
    if a.hy41_decode and not (a.stock and a.ctx==1048576 and a.reset_far_padding
                               and a.trace_committed==2 and not a.prefix_ram and not a.g_replay):
        q.error('invalid decode trial controls')
    if a.g_replay and not (a.stock and a.reset_far_padding and a.trace_committed==2
                           and not a.prefix_ram and (BUILD/'g-ram').is_file()):
        q.error('G replay prerequisites missing')
    return serve(a,files())

if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
        print('HY41 live refused',e,file=sys.stderr,flush=True)
        sys.exit(75)
