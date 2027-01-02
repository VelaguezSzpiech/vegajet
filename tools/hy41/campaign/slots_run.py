#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Submit a bounded TP3 stock diagnostic through vj run hy41 prod -m exact."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from slots_receipt import (ROOT,PROJECT,QUEUE,IDS,collect,probe,sha,write,require,WORK,PAYLOAD,
                           client_argv,route,check_output,source_ids as inventory,wall_offsets,width_for,
                           WATCHER_MIN_NS)
from transcript import clear_queue,admission_frame,same
from drain import strict_json
import telemetry

FROZEN='c0e0f4091ccbf7882b0bc746885108ae9a87bf1c083fd0e1737f4fc178e7edac'
PROOF_SHA='57f9d5a7d1a0f1e667f4ad55cb4b46c7f83fc0d3bd76b331c808dded916dadc2'
PROOF=ROOT/'slots/probe-v2k.sha256'

def source_ids():
    return inventory(PROOF)

def prereqs(width=2):
    require(type(width) is int and width in (2,4),'invalid trial width')
    require(sha(PAYLOAD)==FROZEN and sha(PROOF)==PROOF_SHA,'bounded canary changed')
    subprocess.run(['sha256sum','-c','--strict','--quiet',PROOF],cwd=ROOT,check=True)
    require(not any(os.environ.get(k) for k in ('GPUQ_JOB_ID','GPUQ_CARDS','LD_PRELOAD','LD_AUDIT')),
            'nested lease or unexpected library override')
    require(Path(sys.executable).resolve()==Path('/usr/bin/python3').resolve() and os.getuid()>0,
            'use the workstation system interpreter as the authorized account')
    client=client_argv()+(['--striped'] if width==4 else [])
    subprocess.run(client+['--check-only'],check=True,cwd=WORK)
    return client

def fresh(path):
    require(not os.path.lexists(path),'refusing to overwrite '+str(path))

def observe():
    row=telemetry.read()
    row['clock']=[time.monotonic_ns(),time.time_ns(),time.monotonic_ns()]
    wall_offsets([row])
    return row

def submit(command,file):
    """Stay in the foreground through drain. The in-job Watch handles faults."""
    slug=command[4]
    expected=route(slug)
    require(command==expected['command'] and
            same(strict_json(file('cmd').read_bytes()),dict(expected,sources=source_ids())) and
            file('check').read_bytes()==check_output(slug),'unexpected launch path or precheck')
    proof={name:sha(file(name)) for name in ('cmd','prequeue.json','start.frame','check')}
    require(clear_queue(strict_json(file('prequeue.json').read_bytes())),'wrong admission state')
    stamp=admission_frame(file('start.frame').read_bytes())
    with file('queue').open('xb') as log, file('hw.jsonl').open('x') as out:
        def emit(row):
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
        first=observe()
        emit(first)
        require(tuple(row['uid'] for row in first['cards'])==IDS and telemetry.clean(first)
                and all(row['watts']==200 and row['sclk']==1725 and row['mclk']==1140 and
                        0<row['mem_mC']<=56000 and 0<row['junction_mC']<78000
                        for row in first['cards']),'unclean or hot admission')
        probe.local_stops()
        start=time.monotonic_ns()
        require(stamp+WATCHER_MIN_NS<=first['monotonic_ns']<=first['clock'][2]<=start<=stamp+750000000,
                'late or reversed submission')
        with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=WORK,env=dict(os.environ,TAIL='60'),
                              stdin=subprocess.DEVNULL) as proc:
            write(file('submit.json'),dict(submitted_ns=start,files=proof))
            fault=False
            while proc.poll() is None:
                try:
                    row=observe()
                    emit(row)
                    fault|=not telemetry.clean(row)
                except (OSError,ValueError,KeyError) as err:
                    emit(dict(epoch=time.time(),error=str(err)))
                    fault=True
                try:proc.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
        last=observe()
        emit(last)
        return proc.returncode or (75 if fault or not telemetry.clean(last) else 0)

def launch(slug,client):
    width=width_for(slug)
    output=ROOT/slug
    def file(suffix):return ROOT/(slug+'.'+suffix)
    for p in [output,WORK/'cards'/(slug+'.log')]+[file(k) for k in
            ('rc','queue','prequeue.json','start.frame','check','cmd','hw.jsonl','receipt.json',
             'submit.json')]:fresh(p)
    require(client==client_argv()+(['--striped'] if width==4 else []),'unexpected bounded client')
    expected=route(slug)
    inputs=source_ids()
    require('prod' in (PROJECT/'lanes.cards').read_text().splitlines(),'prod is parked')
    subprocess.run([sys.executable,'-B',PROJECT/'loop.py','gate','prod','-'],cwd=PROJECT,check=True)
    q=subprocess.run([QUEUE,'explain','--cards','0,1,2'],capture_output=True,timeout=10)
    state=strict_json(q.stdout)
    write(file('prequeue.json'),state)
    if q.returncode or not clear_queue(state):
        print('NO SUBMISSION',state.get('result'))
        return 75
    probe.no_stop()
    with file('check').open('xb') as check:
        subprocess.run(expected['check_command'],stdout=check,stderr=subprocess.STDOUT,
                       cwd=WORK,check=True,timeout=50)
    require(file('check').read_bytes()==check_output(slug),'unexpected preflight result')
    for name in ('gpuq-safety','vifted','mi50-guard','mi50-vrmem1-watch'):
        subprocess.run(['systemctl','is-active','--quiet',name],timeout=5,check=True)
    sys.path.insert(0,str(ROOT/probe.SUP))
    from guarded import Watch
    monitor=Watch()
    for i in range(3):
        frame=telemetry.read()
        require(tuple(row['uid'] for row in frame['cards'])==IDS and telemetry.clean(frame),
                'invalid inventory or RAS')
        if not monitor.publish(file('start.frame')):
            print('NO SUBMISSION pending cooldown')
            return 76
        if i<2:time.sleep(.25)
    command=expected['command']
    write(file('cmd'),dict(expected,sources=inputs))
    require(inputs==source_ids(),'input changed during preflight')
    require(inputs[str(PAYLOAD)]==FROZEN and inputs[str(PROOF)]==PROOF_SHA,'canary drift on launch')
    subprocess.run(['sha256sum','-c','--strict','--quiet',PROOF],cwd=ROOT,check=True)
    receipt=dict(status='INCOMPLETE',outer_drain_verified=False)
    rc=submit(command,file)
    with file('rc').open('x') as out: print(rc,file=out)
    try:
        require(inputs==source_ids(),'input changed while running')
        subprocess.run(['sha256sum','-c','--strict','--quiet',PROOF],cwd=ROOT,check=True)
        receipt=collect(slug)
    except Exception as e:
        receipt.update(error=f'{type(e).__name__}: {e}',launcher_rc=rc)
    write(file('receipt.json'),receipt)
    print(receipt['status'],file('receipt.json'),receipt.get('error',''))
    return rc or (0 if receipt.get('outer_drain_verified') else 1)

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(allow_abbrev=False)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only',action='store_true')
    mode.add_argument('--run')
    p.add_argument('--striped',action='store_true',help='check the fixed four-way driver with --check-only')
    a=p.parse_args()
    if a.run and a.striped:p.error('--run selects width from the slots2 or slots4 prefix')
    client=prereqs(width_for(a.run) if a.run else (4 if a.striped else 2))
    if a.run:sys.exit(launch(a.run,client))
