#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""In-job HY41 canary. Requires a preexisting project-approved TP3 lease.

The default tiny section submits just one short raw request. Each paired
section uses one engine load. Only the very first turn starts a cold process.
The diagnostics are deliberately excluded from speed measurements.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time

from cases import Case, boundary
from compare import compare, read_trace, require


REPO = Path(__file__).resolve().parents[3]
LAUNCHER = REPO / 'vegajet-run'
SECTIONS = {'tiny': (128,), '2633': (2633,), '3497': (3497,),
            'pair': (2633,3497), 'reverse': (3497,2633)}
# The project card.sh outer guard uses a stricter junction stop.
LIMITS = (min(72,int(os.getenv("GUARD_MEM",72))),min(82,int(os.getenv("GUARD_JUNCTION",82))),126)
CONTEXT = 262144


def requests(section):
    for n in SECTIONS[section]:
        if section == 'tiny':
            yield Case(section,'tiny',boundary(n),budget=1)
        else:
            for tag in ('first','warm'):
                yield Case(section,f'{n}-{tag}',boundary(n))


def command(args,port):
    cmd = [str(LAUNCHER),'serve','hy41','--model',str(args.model.resolve()),
           '--ctx',str(CONTEXT),'--stock','--port',str(port),'--trace-committed',str(args.trace_committed)]
    if args.reset_far_padding:
        cmd.append('--reset-far-padding')
    return cmd


def choose_port(requested):
    # Check that the port is free. Do not send requests until *our* child
    # confirms its own bind and native READY for this port and configuration.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',requested))
        return sock.getsockname()[1]


def http_json(port,path,payload=None):
    connection = http.client.HTTPConnection('127.0.0.1',port,timeout=90 if payload else 3)
    try:
        if payload is None:
            connection.request('GET',path)
        else:
            connection.request('POST',path,json.dumps(payload).encode(),
                               {'Content-Type':'application/json','Connection':'close'})
        response = connection.getresponse()
        require(response.status == 200,f'{path}: HTTP {response.status}')
        body = response.read(1048577)
        require(len(body) <= 1048576, 'oversized response')
        return json.loads(body)
    finally:
        # Disconnect on timeout or cancellation. The adapter will STOP and
        # drain an in-flight turn. The guard owns the server process group.
        connection.close()


def validate_health(health):
    for key,value in dict(status='ok',model='hy4.1-flash',context=CONTEXT,
                          active_slots=1,weights='stock',waiting=0).items():
        require(health.get(key) == value, 'unmatched health field '+key)
    heat = health['temperature']
    require(isinstance(heat,list) and len(heat)==5 and all(type(v) is int for v in heat)
            and all(0 < v < limit for v,limit in zip(heat,LIMITS))
            and 0 <= time.monotonic_ns()-heat[4] <= 750_000_000 and heat[3] in (0,1),
            'missing, stale or unsafe thermal frame')
    return heat[3] == 0


def validate_response(case,response,trace,args):
    b = trace['begin']
    ident = case.identity()
    for key,value in dict(prompt=len(case.prompt), input=ident['input'], context=CONTEXT,
                          kv=8,budget=case.budget,drafts=0,cache='off',source='miss',reused=0,
                          reset=int(args.reset_far_padding),detail=int(args.trace_committed==2)).items():
        require(b[key] == value, 'trace mismatch: '+key)
    require((trace['reader'] is not None) == (len(case.prompt) >= 512), 'unexpected reader path')
    ids = response['token_ids']
    require(isinstance(ids,list) and len(ids) == case.budget and all(type(t) is int for t in ids)
            and ids == [row['id'] for row in trace['rows']], 'missing or mismatched HTTP token IDs')
    require(len(response['choices']) == 1 and
            response['choices'][0]['finish_reason'] == trace['end']['reason'] == 'length',
            'canary requires the full fixed continuation')
    usage = response['usage']
    require(usage['prompt_tokens'] == len(case.prompt) and usage['completion_tokens'] == len(ids)
            and usage['total_tokens'] == len(ids)+len(case.prompt)
            and usage['prompt_tokens_details']['cached_tokens'] == 0, 'incorrect usage or cache hit')
    timing = response['timings']
    require(timing['reused_tokens'] == timing['drafts_offered'] == timing['drafts_taken'] == 0
            and timing['prefix_source'] == 'miss' and timing['rounds'] == len(ids)-1,
            'unexpected reuse or speculative work')


def wait_ready(proc,log,port):
    marker = f'ready on http://127.0.0.1:{port}, context {CONTEXT}, stock weights'
    with log.open(errors='replace') as f:
        pending = ''
        while True:
            require(proc.poll() is None, f'server exited before READY ({proc.returncode})')
            pending += f.read()
            if marker in pending.splitlines():
                return
            pending = pending.rsplit('\n',1)[-1]
            time.sleep(.2)


def mirror_failures(log,done):
    # card.sh watches its own log for native completion faults. Preserve
    # this signal even though the full private trace lives under DEV_BULK.
    with log.open(errors='replace') as f:
        pending = ''
        while True:
            final = done.is_set()
            pending += f.read()
            lines = pending.split('\n')
            pending = '' if final else lines.pop()
            for line in lines:
                if any(marker in line for marker in ('completion failed GPU', 'not drained',
                           'FATAL', 'HY41 guard refusal', 'STOPPED', 'peak HBM, junction')):
                    print(line,file=sys.stderr,flush=True)
            if final:
                return
            done.wait(.1)


def read_peaks(text):
    # Device destruction occurs after the address-check receipt. KFD may
    # quarantine a queue or allocation without changing the process status.
    require(not re.search(r'quarantin|release refused:|SDMA fence timeout|uncertain submission',
                          text,re.I),'unclean KFD teardown or submission')
    require(not any(marker in text for marker in ('completion failed GPU','HY41 guard refusal',
            'FATAL', 'STOPPED by a signal')), 'guard refusal or native failure')
    peaks, = re.findall(r'^peak HBM, junction, VrMem1 raw (\[[0-9, ]+\])$', text, re.M)
    values = json.loads(peaks)
    require(len(values)==3 and all(type(v) is int and 0<v<limit for v,limit in zip(values,LIMITS)),
            'invalid peak readings')
    require(re.findall(r'^engine ended with ([-0-9]+)$', text, re.M)==['0'], 'unclean native exit')
    return values


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    with path.open('x') as out:
        json.dump(data,out,sort_keys=True,allow_nan=False,indent=2)
        out.write('\n')


def run(args):
    job = os.getenv('GPUQ_JOB_ID')
    if not job or os.getenv('GPUQ_CARDS') != '0,1,2':
        print('REFUSE: needs an existing project-approved gpuq TP3 job',file=sys.stderr)
        return 75
    if subprocess.run(['gpuq','verify'], timeout=5).returncode:
        return 75
    out = args.out.resolve()
    home = Path(os.environ.get('VEGAJET_HOME') or REPO).resolve()
    if os.getenv('DEV_BULK'):
        root = Path(os.environ['DEV_BULK']).resolve()/'builds'/'hy41'
    else:
        root = next((p for p in home.parents if p.name=='hy41' and p.parent.name=='builds'), None)
    require(root and out.is_relative_to(root) and out != root,'use a new HY41 bulk run directory')
    build = home/'build/engines/hy41'
    require((build/'diagnostic').read_text().strip() == '1', 'expected a diagnostic build')
    os.umask(0o077)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    port = choose_port(args.port)
    cmd = command(args,port)
    log = out/'server.log'
    start = time.monotonic()
    report = dict(verdict='FAILED',section=args.section,job=job,command=cmd,home=str(home),
                  reset=args.reset_far_padding,trace_level=args.trace_committed,started=time.time(),
                  samples=[],pairs=[],timeout=args.timeout,sha256={str(p):sha(p) for p in
                    [LAUNCHER,Path(__file__),Path(__file__).with_name('cases.py'),
                     Path(__file__).with_name('compare.py'),build/'runtime.sha256',build/'hy41_flash']})
    write(out/'manifest.json',report)
    proc = None
    requested = []
    interruptible = False
    rc = 1
    done = threading.Event()
    mirror = threading.Thread(target=mirror_failures,args=(log,done),daemon=True)

    def stop(signum,frame):
        nonlocal interruptible
        requested.append(signum)
        if interruptible:
            interruptible = False
            raise InterruptedError(f'interrupted by signal {signum}')

    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP,signal.SIGALRM):
        signal.signal(sig,stop)
    signal.alarm(args.timeout)
    try:
        with log.open('xb') as stream:
            mirror.start()
            require(not requested,'interrupted before launch')
            proc = subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            interruptible = True
            require(not requested,'interrupted during launch')
            wait_ready(proc,log,port)
            report['ready_seconds'] = time.monotonic()-start
            first = {}
            for i,case in enumerate(requests(args.section)):
                while True:
                    require(proc.poll() is None,'server exited between requests')
                    health = http_json(port,'/health')
                    if validate_health(health):
                        break
                    time.sleep(.2)
                t0 = time.monotonic()
                response = http_json(port,'/v1/completions',case.request())
                sample = dict(**case.identity(),cold_process=(i==0),start=t0,
                              elapsed=time.monotonic()-t0,temperature=health['temperature'],
                              ids=response['token_ids'],usage=response['usage'],timings=response['timings'])
                write(out/(case.label+'.json'),sample)
                with log.open(errors='replace') as f:
                    records = read_trace(f)
                require(len(records)==i+1, 'unexpected request traffic or missing trace')
                name = next(reversed(records))
                trace = records[name]
                validate_response(case,response,trace,args)
                sample['server_case'] = name
                report['samples'].append(sample)
                n = len(case.prompt)
                if n in first:
                    v = compare(first[n],trace,raw_off=True)
                    report['pairs'].append(dict(n=n,**v))
                else:
                    first[n] = trace
            require(proc.poll() is None,'server exited before planned shutdown')
            rc = 0 if all(p['diagnostic_match'] for p in report['pairs']) else 1
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        interruptible = False
        signal.alarm(0)
        if proc is not None:
            # Signal only the guard. It owns, monitors and drains the nested
            # process group. Never kill the monitor and orphan a native worker.
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            else:
                rc = 1
                report.setdefault('error','server stopped before shutdown')
            report['server_exit'] = proc.wait()
            if proc.returncode:
                rc = 75 if proc.returncode == 75 else 1
                report.setdefault('error',f'guard or server exit {proc.returncode}')
        done.set()
        if mirror.ident is not None:
            mirror.join()
        if log.exists():
            report['server_sha256'] = sha(log)
            try:
                body = log.read_text(errors='replace')
                report['peaks_hbm_junction_vrmem1_raw'] = read_peaks(body)
                if rc == 0:
                    require(list(read_trace(body.splitlines(True))) ==
                            [s['server_case'] for s in report['samples']], 'unexpected trailing traffic')
            except ValueError as exc:
                report.setdefault('error',f'guard evidence: {exc}')
                rc = rc or 1
        if requested:
            rc = 124 if signal.SIGALRM in requested else 75
            report['signals'] = requested
        if rc == 0:
            report['verdict'] = 'OBSERVED_MATCH' if report['pairs'] else 'TINY_ONLY'
        elif 'error' not in report and not requested and report['pairs']:
            report['verdict'] = 'HOLD_DRIFT'
        report.update(exit=rc,elapsed=time.monotonic()-start)
        write(out/'result.json',report)
        print(report['verdict'],out/'result.json',flush=True)
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--section',choices=SECTIONS,default='tiny')
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--timeout',type=int,default=150,help='seconds before shutdown, leave lease cleanup time')
    parser.add_argument('--trace-committed',type=int,choices=(1,2),default=1)
    parser.add_argument('--reset-far-padding',action='store_true')
    args = parser.parse_args()
    require(args.port == 0 or 1024 <= args.port <= 65535,'invalid port')
    require(0 < args.timeout <= 155,'allow time for startup and shutdown in 180 s card jobs')
    return run(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,subprocess.SubprocessError) as exc:
        sys.exit(f'canary refused: {exc}')
