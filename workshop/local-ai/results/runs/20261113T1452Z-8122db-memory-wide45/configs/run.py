#!/usr/bin/env python3
"""Inspect by default; --run requires the existing safeguards. No hardware writes."""
import argparse, datetime, fcntl, json, os, re, signal, struct, subprocess, sys, time, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CARDS = ('<pci-45>', '<pci-48>')
NAME = 'mi50-memcheck-8122db'
IMAGE = 'xxdoman/llama-mi50-rocm7.2:v5'
DOCKER = ['sudo', '-n', 'docker']
STOP = False

def command(args, timeout=0.2):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except BaseException:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        p.communicate(timeout=0.1); raise
    if p.returncode: raise RuntimeError(f'{args!r}: exit={p.returncode}: {err.strip()}')
    return out

def snapshot(cursor):
    active = command(['systemctl', 'is-active', 'mi50-guard.service', 'mi50-vrmem1-watch.service']).split()
    now = time.time(); run = ROOT / 'run'
    raw, epoch = (run / 'vrmem1').read_text().split()
    s = dict(active=active, heartbeat_age=now-(run/'heartbeat').stat().st_mtime,
             vr_age=now-float(epoch), vrmem1=int(raw), cards={},
             flags=[n for n in ('TRIPPED', 'NO-GPU-STOP', 'THERMAL-TEST-STOP', 'MI50-MEMORY-STOP') if (run/n).exists()])
    fans = [h for h in Path('/sys/class/hwmon').glob('hwmon*') if (h/'name').read_text().strip() == 'it8686']
    if len(fans) != 1: raise ValueError('blower identity')
    s['rpm'] = int((fans[0]/'fan4_input').read_text())
    for pci in CARDS:
        d = Path('/sys/bus/pci/devices') / pci
        if (d/'vendor').read_text().strip() != '0x1002' or (d/'device').read_text().strip() != '0x66a1': raise ValueError('PCI identity')
        hw, = list((d/'hwmon').glob('hwmon*'))
        data = (d/'gpu_metrics').read_bytes()
        if len(data) != 80 or struct.unpack_from('<HBB', data) != (80,1,0): raise ValueError('metrics layout')
        ras = {}
        for p in sorted((d/'ras').glob('*_err_count')):
            lines = p.read_text().splitlines()
            if not lines or any(not re.fullmatch(r'(ce|ue|de):\s*\d+', x) for x in lines): raise ValueError('RAS format')
            counts = dict(x.split(':',1) for x in lines)
            if not {'ce','ue'} <= counts.keys(): raise ValueError('RAS counters missing')
            ras[p.name] = {k:int(v) for k,v in counts.items()}
        if not {'umc_err_count','gfx_err_count'} <= ras.keys(): raise ValueError('RAS missing')
        s['cards'][pci] = dict(temps=list(struct.unpack_from('<6H', data,16)),
            cap=int((hw/'power1_cap').read_text()), vram_used=int((d/'mem_info_vram_used').read_text()), ras=ras,
            bad=(d/'ras/gpu_vram_bad_pages').read_text().strip(), event=(d/'ras/event_state').read_text())
    s['kernel'] = command(['journalctl','-k','--after-cursor='+cursor,'--no-pager','-o','cat','--quiet'])
    return s

def policy(s, baseline=None):
    def require(ok, why):
        if not ok: raise ValueError(why)
    try:
        require(s['active'] == ['active','active'], 'safety service inactive')
        require(not s['flags'], 'stop flag')
        # Watcher rounds epoch to nearest second; permit only that rounding skew.
        require(0 <= s['heartbeat_age'] < 5 and -0.5 <= s['vr_age'] < 5, 'stale heartbeat')
        require(40 <= s['vrmem1'] < 128 and s['rpm'] >= 500, 'hidden temperature/blower')
        require(not re.search(r'GPU reset|GPU fault|ring.*timeout|amdgpu.*reset', s['kernel'], re.I), 'kernel reset/fault')
        require(set(s['cards']) == set(CARDS), 'device set')
        for pci,c in s['cards'].items():
            require(c['cap'] == 150000000, 'cap drift')
            require(len(c['temps']) == 6 and all(0 < t < limit for t,limit in zip(c['temps'],(75,85,75,75,75,75))), 'temperature')
            require(not c['bad'], 'bad pages')
            require({'umc_err_count','gfx_err_count'} <= c['ras'].keys(), 'RAS missing')
            require(all(v >= 0 and (k == 'ce' or v == 0) for r in c['ras'].values() for k,v in r.items()), 'RAS UE/deferred')
            if baseline:
                require(c['ras'] == baseline['cards'][pci]['ras'], 'RAS delta/reset')
                require(c['event'] == baseline['cards'][pci]['event'], 'RAS event')
    except (AssertionError, KeyError, TypeError, ValueError) as e: return str(e) or 'invalid telemetry'
    return None

def read_sample(cursor):
    return json.loads(command([sys.executable, str(Path(__file__).resolve()), '--snapshot', cursor], 0.4))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bdf', choices=CARDS); ap.add_argument('--run', action='store_true')
    ap.add_argument('--mib', type=int, default=256, choices=range(1,24577), metavar='1..24576')
    ap.add_argument('--seconds', type=int, default=15, choices=range(1,16), metavar='1..15')
    ap.add_argument('--log', type=Path, default=HERE / ('memory-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.jsonl'))
    a = ap.parse_args(); rc = 0; child = None; owned = False; cursor = None
    token = uuid.uuid4().hex
    # ponytail: one global lease and one exact container; no concurrent diagnostic cards.
    with (ROOT/'run/gpu.lock').open('a') as lease, a.log.open('x') as log:
        def record(event, **data):
            line = json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), event=event, **data))
            log.write(line+'\n'); log.flush(); print(line, flush=True)
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cursor = command(['journalctl','-k','-n','1','--show-cursor','--no-pager','-o','cat'],1).rsplit('-- cursor: ',1)[1].strip()
            baseline = read_sample(cursor); record('baseline', bdf=a.bdf, state=baseline)
            reason = policy(baseline)
            if reason: raise RuntimeError(reason)
            if any(not 0 <= c['vram_used'] < 1<<30 for c in baseline['cards'].values()): raise RuntimeError('preflight VRAM >=1GiB/invalid')
            if not a.run: record('inspect', ready=True, run=False)
            else:
                binary = HERE/'mi50-memcheck'
                if not binary.is_file() or not os.access(binary,os.X_OK): raise RuntimeError('build executable first')
                existing = command(DOCKER+['ps','-aq','--filter','name=^/'+NAME+'$'],1).strip()
                if existing: raise RuntimeError('named container already exists; not owned, refusing')
                deadline = time.monotonic()+30
                owned = True  # Even a timed-out create may have reached the daemon; cleanup checks our label.
                container_id = command(DOCKER+['create','--pull=never','--name',NAME,'--label','mi50.memory.owner='+token,'--network','none','--read-only',
                    '--tmpfs','/tmp:rw,nosuid,size=128m','-e','TMPDIR=/tmp','-e','HOME=/tmp',
                    '-e','HIP_VISIBLE_DEVICES=0,1','-e','ROCR_VISIBLE_DEVICES=0,1',
                    '--cap-drop','ALL','--device','/dev/kfd','--device','/dev/dri','--mount',f'type=bind,src={binary},dst=/diag/mi50-memcheck,readonly',
                    '--entrypoint','/diag/mi50-memcheck',IMAGE,a.bdf,str(a.mib),str(a.seconds)],2).strip()
                if not re.fullmatch(r'[0-9a-f]{64}',container_id): raise RuntimeError('invalid created container ID')
                with (a.log.with_suffix('.output')).open('x+') as output:
                    state = read_sample(cursor); record('prestart',state=state)
                    reason = policy(state,baseline)
                    if any(not 0 <= c['vram_used'] < 1<<30 for c in state['cards'].values()): raise RuntimeError('prestart VRAM >=1GiB/invalid')
                    if reason or STOP or time.monotonic() >= deadline: raise RuntimeError(reason or 'stop/deadline')
                    child = subprocess.Popen(DOCKER+['start','-a',container_id], stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                    while True:
                        tick = time.monotonic()
                        if STOP or tick >= deadline: raise RuntimeError('user stop' if STOP else '30s wall deadline')
                        state = read_sample(cursor); record('sample',state=state)
                        reason = policy(state,baseline)
                        if reason or STOP or time.monotonic() >= deadline: raise RuntimeError(reason or 'stop/deadline')
                        if child.poll() is not None:
                            state = json.loads(command(DOCKER+['inspect','--format','{{json .State}}',container_id],0.3))
                            if state['Running']: raise RuntimeError('attach exited while container still running')
                            rc = child.returncode or int(state['ExitCode'])
                            output.seek(0); record('diagnostic_output',text=output.read(),returncode=rc)
                            if rc: raise RuntimeError(f'diagnostic exit={rc}')
                            break
                        time.sleep(max(0,0.5-(time.monotonic()-tick)))
        except BaseException as e:
            rc = rc or 1; record('error',error=repr(e))
        finally:
            if owned:
                try:
                    ids = command(DOCKER+['ps','-aq','--filter','name=^/'+NAME+'$','--filter','label=mi50.memory.owner='+token],1).split()
                    if len(ids) > 1: raise RuntimeError('ambiguous owned container')
                    if ids: command(DOCKER+['rm','-f',ids[0]],3)
                except BaseException as e: rc = rc or 1; record('cleanup_error',error=repr(e))
                try:
                    if child and child.poll() is None:
                        os.killpg(child.pid,signal.SIGKILL); child.wait(timeout=1)
                except BaseException as e: rc = rc or 1; record('cleanup_error',error=repr(e))
                try:
                    remaining = command(DOCKER+['ps','-aq','--filter','name=^/'+NAME+'$'],1).strip()
                    if remaining: raise RuntimeError('container still present: '+remaining)
                    record('container_absent',name=NAME)
                except BaseException as e: rc = rc or 1; record('cleanup_error',error=repr(e))
            if cursor:
                try:
                    post = read_sample(cursor); record('poststate',state=post)
                    reason = policy(post,locals().get('baseline'))
                    if reason: rc = rc or 1; record('post_error',error=reason)
                except BaseException as e: rc = rc or 1; record('post_error',error=repr(e))
            record('result',status=rc)
    return rc

if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--snapshot':
        print(json.dumps(snapshot(sys.argv[2]))); sys.exit(0)
    def stop(*_):
        global STOP
        STOP = True
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,stop)
    sys.exit(main())
