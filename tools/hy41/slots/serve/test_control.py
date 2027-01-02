#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Test private owner pipe inheritance, shutdown races and CLI admission on CPU.

Never enter the guard or production service. Exercise the sealed owner sender
and adapter receiver with real inherited stdin, a synthetic-rank C++ service
and two intervening processes (exec and a separate process group).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import test_transport as t
from seal_transport import RUNTIME, SERVE, HOST, need, verified

def peer(width,home,scenario):
    sys.path.insert(0,str(home/RUNTIME))
    # Refuse to substitute a Python object different from the sealed code.
    module=t.independent
    need(Path(module.__file__).read_bytes()==(home/RUNTIME/'independent.py').read_bytes(),
         'unsealed pipe module')
    owner=module.IndependentPipe(width,0)
    ci,co=os.pipe()
    ei,eo=os.pipe()
    verified(t.PROBE,t.DRIVER)
    with tempfile.TemporaryFile(dir=SERVE) as log, \
         subprocess.Popen([t.PROBE,str(width),f'{ci}:{eo}'],pass_fds=(ci,eo),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.DEVNULL,
            env=dict(HY41_TRACE_COMMITTED='2',HY41_RESET_FAR_PADDING='1')) as child:
        os.close(ci)
        os.close(eo)
        with os.fdopen(co,'wb',0) as writer, os.fdopen(ei,'rb',0) as receiver:
            owner.attach(child,writer,receiver)
            signal.signal(signal.SIGINT,lambda *_:child.poll() is None and child.send_signal(signal.SIGINT))
            until=time.monotonic()+3
            while not owner.context and child.poll() is None and time.monotonic()<until:
                time.sleep(.002)
            need(owner.context==262144,'synthetic worker did not start')
            busy=scenario=='busy'
            if busy:
                # A mailbox has been accepted but its handler has not read END.
                it=owner.ask([35]*2633,24,False,' off')
                next(it)
                def finish():
                    end=time.monotonic()+2
                    while not owner._closing and time.monotonic()<end:
                        time.sleep(.005)
                    if owner._closing:
                        try:
                            next(owner.ask([37]*2633,24,False,' off'))
                        except RuntimeError as err:
                            if 'draining' in str(err):result.append('new rejected')
                    if list(it)[-1][0]=='END':result.append('inflight finished')
                result=[]
                waiter=threading.Thread(target=finish,daemon=True)
                waiter.start()
            print('CPU READY',flush=True)
            try:
                status=owner.wait_for_drain(0,t.FIXTURE_KEY)
            except RuntimeError as exc:
                if child.poll() is None:child.kill()
                child.wait(timeout=2)
                print('REJECT',exc,flush=True)
                return 71
            if busy:
                waiter.join(2)
                need(result==['new rejected','inflight finished'],'admission race')
            log.seek(0)
            rows=log.read()
            if status!=0:
                need(b'HY41SLOT DRAIN ' not in rows,'interrupted drain credited')
                print('INTERRUPTED',status,flush=True)
                return 72
            need(rows.startswith(b'CPU_FIXTURE ') and rows.count(b'HY41SLOT DRAIN ')==1
                 and owner.gone.is_set() and not owner._listener.is_alive()
                 and not owner._jobs and not owner.waiting and owner._eof_sent,'incomplete drain')
            print('CPU DRAIN',scenario,flush=True)
            return 0

def check(home,width,scenario,sender):
    # The exec boundary and process-session boundary mirror descriptor
    # inheritance only. This is intentionally not a thermal simulation.
    interpreter=[sys.executable,'-IB']
    cmd=interpreter+['-c','import os,sys; os.execv(sys.argv[1],sys.argv[1:])']
    cmd+=interpreter+['-c','import subprocess,sys; sys.exit(subprocess.call(sys.argv[1:],start_new_session=True))']
    cmd+=interpreter+[str(Path(__file__).resolve()),home.name,scenario,str(width)]
    frame=b'DRAIN '+t.FIXTURE_KEY.encode()+b'\n'
    controls={'absent':b'', 'wrong':frame.replace(b'de',b'ff'), 'extra':frame+b'X',
              'duplicate':frame*2, 'short':frame[:-1], 'no-eof':frame}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0) as child:
        hello=child.stdout.readline()
        ready=child.stdout.readline()
        need(b'ready on http:' in hello and ready==b'CPU READY\n','missing fixture startup')
        start=time.monotonic()
        if scenario=='interrupt':
            # Ask only the fixture process to take the real interrupt path.
            with open('/proc/'+str(child.pid)+'/task/'+str(child.pid)+'/children') as f:
                pids=f.read().split()
            need(len(pids)==1,'ambiguous fixture')
            pid=int(pids[0])
            need(os.getpgid(pid)==pid and os.getsid(pid)==pid and
                 str(Path(__file__).resolve()).encode() in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0'),
                 'unexpected fixture child')
            os.killpg(pid,signal.SIGINT)
        elif scenario=='fragment':
            for b in frame:os.write(child.stdin.fileno(),bytes((b,)))
            child.stdin.close()
        elif scenario in controls:
            os.write(child.stdin.fileno(),controls[scenario])
            if scenario!='no-eof':child.stdin.close()
        else:sender(child.stdin,t.FIXTURE_KEY)
        code=child.wait(timeout=8)
        out=child.stdout.read()
        err=child.stderr.read()
        elapsed=time.monotonic()-start
        if scenario in ('idle','busy','fragment'):
            need(code==0 and out==b'CPU DRAIN '+scenario.encode()+b'\n' and not err,'unclean CPU exit')
        elif scenario=='interrupt':
            need(code==72 and out.startswith(b'INTERRUPTED ') and elapsed<3,'interrupt misclassified')
        else:
            need(code==71 and out.startswith(b'REJECT ') and b'CPU DRAIN' not in out,'invalid drain accepted')
        return dict(width=width,case=scenario,rc=code,result=out.decode().strip(),elapsed=elapsed)

def cli(home,width):
    model=str(t.MODEL)
    tool=[sys.executable,'-IB',str(home/'vegajet-run'),'serve','hy41','--model',model,'--dry-run']
    valid=dict(ctx='262144',stock=None,chats=str(width),**{'slot-width':str(width),
               'trace-committed':'2','reset-far-padding':None})
    cases=[valid,{**valid,'slot-width':'3'},{**valid,'chats':'1'},
           {**valid,'ctx':'1048576'},{**valid,'ctx':'524288'},{**valid,'trace-committed':'1'},
           {**valid,'prefix-ram':None},{**valid,'session-mib':'768','session-slots':'8'},
           {**valid,'hy41-decode':'D01'},{**valid,'turbo':None}]
    for k in ('stock','slot-width','reset-far-padding','trace-committed'):
        cases.append({j:x for j,x in valid.items() if j!=k})
    results=[]
    for i,case in enumerate(cases):
        cmd=tool+[arg for k,v in case.items() for arg in (['--'+k] if v is None else ['--'+k,v])]
        p=subprocess.run(cmd,capture_output=True,env=dict(os.environ,VEGAJET_HOME=str(home)),timeout=15,text=True)
        need((p.returncode==0)==(i==0) and 'Traceback' not in p.stderr,'CLI case '+str(i))
        if i==0:
            tokens=p.stdout.strip().split()
            need(tokens[2]==str(home/RUNTIME/'guarded.py') and tokens[5]==str(home/RUNTIME/'hy41_serve.py')
                 and tokens[6:]==['--work-dir',model,'--port','8100','--ctx','262144','--stock','--no-drafts',
                                  '--slot-width',str(width)],'CLI route mismatch')
        results.append(dict(args=case,stdout=p.stdout,stderr=p.stderr,code=p.returncode))
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('scenario',nargs='?')
    parser.add_argument('width',nargs='?',type=int,choices=(2,4))
    a=parser.parse_args()
    need(re.fullmatch('sealed-tag-[ab][0-9]+',a.archive) and not os.getenv('GPUQ_JOB_ID')
         and not os.getenv('GPUQ_CARDS') and not os.getenv('HY41_HEAT'),'CPU archives only')
    home=SERVE/a.archive
    need((home/'COMMIT').read_text().strip()==HOST,'host identity')
    if a.scenario:return peer(a.width,home,a.scenario)
    sender=t.drain_sender((home/'server.py').read_text())
    for bad in ('', 'a', 'G'*32, 'f'*31, 'f'*33, '0'*32+'\n'):
        try:sender(None,bad)
        except ValueError:pass
        else:raise AssertionError('bad drain identity')
    with open(os.devnull,'rb') as badfd:
        try:t.independent.IndependentPipe.control(badfd.fileno(),t.FIXTURE_KEY)
        except RuntimeError:pass
        else:raise AssertionError('accepted nonpipe')
    results=[]
    for width in (2,4):
        for case in ('idle','busy','fragment','wrong','absent','short','extra','duplicate','interrupt','no-eof'):
            results.append(check(home,width,case,sender))
    print(json.dumps(dict(cpu_fixture=True,device_measurements=0,controls=results,
                          dry_runs={w:cli(home,w) for w in (2,4)},identity_rejections=7,
                          receipt=hashlib.sha256((home/'live.sha256').read_bytes()).hexdigest()),
                     sort_keys=True,allow_nan=False))
    return 0

if __name__=='__main__':sys.exit(main())
