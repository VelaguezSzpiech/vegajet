#!/usr/bin/env python3
"""Disposable vLLM load/generation smoke with an independent container safety monitor."""
import argparse
import json
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path('$HOME/local-ai')

def docker(*args, timeout=20):
    return subprocess.run(['sudo', '-n', 'docker', *args], capture_output=True, text=True, timeout=timeout)

def remove_container(name, seconds=60):
    """Remove rather than just kill: a concurrent start cannot revive a removed ID."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            docker('rm', '-f', name)
            check = docker('ps', '-aq', '--filter', 'name=^/' + name + '$')
            if check.returncode == 0 and not check.stdout.strip():
                return True
        except (OSError, subprocess.TimeoutExpired):
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)

def safety_reason(s, tripped):
    if tripped: return 'guard TRIPPED'
    if s['cap'] != 200: return 'cap mismatch'
    if s['guard_age'] > 5: return 'guard heartbeat stale'
    if s['edge'] >= 80 or s['hbm'] >= 75 or s['junction'] >= 90: return 'thermal trip'
    if s['fan_mode'] not in (0, 1) or s['fan_rpm'] < 800: return 'fan trip'
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--command', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--port', type=int, default=18112)
    ap.add_argument('--deadline', type=int, default=900)
    a = ap.parse_args()
    cmd = json.loads(Path(a.command).read_text())
    assert cmd[:4] == ['sudo', '-n', 'docker', 'run']
    assert cmd[cmd.index('--name') + 1] == a.name and a.name.startswith('mi50-vllm-audit-')
    assert '--device=/dev/kfd' in cmd
    assert cmd[cmd.index('--network') + 1] == 'host'
    assert not any(x.split('=')[0] in ('--privileged', '--cap-add', '--pid', '--restart') for x in cmd)
    mount_args = [x for i, x in enumerate(cmd) if cmd[i-1] in ('-v','--volume','--mount') or x.startswith(('-v','--volume=','--volume','--mount='))]
    for x in cmd:
        assert 'docker.sock' not in x
        if ':/sys' in x or ':/proc' in x: raise AssertionError('sensitive container mount: '+x)
    for x in mount_args:
        host = x.split('=',1)[1] if x.startswith(('--volume=','--mount=')) else x
        host = host.split(':',1)[0] if not host.startswith('--mount') else host.split('source=',1)[-1].split(',',1)[0]
        assert not host.startswith(('/sys','/proc')), 'sensitive host mount: '+x
    check = docker('ps', '-aq', '--filter', 'name=^/' + a.name + '$')
    assert check.returncode == 0, check.stderr
    assert not check.stdout.strip(), 'trial container name already exists'
    with socket.socket() as s:
        assert s.connect_ex(('127.0.0.1', a.port)) != 0, 'trial port is occupied'
    dev = Path('/sys/class/drm/card1/device')
    assert (dev/'device').read_text().strip() == '0x66a1'
    gpu = next(p for p in (dev/'hwmon').glob('hwmon*') if (p/'name').read_text().strip() == 'amdgpu')
    fan = next(p for p in Path('/sys/class/hwmon').glob('hwmon*') if (p/'name').read_text().strip() == 'it8792')
    prefix = Path(a.prefix)
    state = {'outcome': 'running', 'phase': 'startup', 'command': cmd, 'started': time.time()}
    samples = []
    stop = threading.Event()
    tripped = threading.Event()
    lock = threading.Lock()
    monitor_thread = None
    proc = None
    created = False

    def sample():
        now = time.time()
        def value(name, scale=1): return int((gpu/name).read_text()) / scale
        return {'epoch': now, 'phase': state['phase'], 'edge': value('temp1_input',1000),
                'junction': value('temp2_input',1000), 'hbm': value('temp3_input',1000),
                'power': value('power1_input',1e6), 'cap': value('power1_cap',1e6),
                'sclk': value('freq1_input',1e6), 'mclk': value('freq2_input',1e6),
                'busy': int((dev/'gpu_busy_percent').read_text()),
                'vram_mib': int((dev/'mem_info_vram_used').read_text())/2**20,
                'fan_mode': int((fan/'pwm2_enable').read_text()),
                'fan_rpm': int((fan/'fan2_input').read_text()),
                'guard_age': now-float((ROOT/'run/heartbeat').read_text())}

    def monitor():
        pin = None
        try:
            with open(str(prefix)+'.telemetry.jsonl','a') as f:
                while not stop.is_set():
                try:
                    s = sample(); samples.append(s)
                    f.write(json.dumps(s)+'\n'); f.flush()
                    why = safety_reason(s, (ROOT/'run/TRIPPED').exists())
                    if s['busy'] >= 90 and s['sclk'] <= 1000 and s['mclk'] <= 400:
                        if pin is None: pin = time.monotonic()
                        elif time.monotonic()-pin >= 5: why = 'clock pin trip'
                    else: pin = None
                    if time.time()-state['started'] > a.deadline: why = 'trial deadline'
                except Exception as ex:
                    why = 'telemetry failure: '+repr(ex)
                if why:
                    with lock:
                        state['outcome'] = why
                        tripped.set()
                    # Keep trying while the container could still be alive.
                    while not remove_container(a.name):
                        print('SAFETY_CLEANUP_RETRY container absence not confirmed', flush=True)
                    return
                stop.wait(1)

    def api(path, body=None, timeout=5):
        req = urllib.request.Request(f'http://127.0.0.1:{a.port}'+path,
            data=None if body is None else json.dumps(body).encode(), headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
            return json.loads(raw) if raw else {}

    def interrupted(signum, frame):
        raise SystemExit('interrupted by signal '+str(signum))

    for sig in (signal.SIGTERM, signal.SIGHUP): signal.signal(sig, interrupted)
    pre = sample()
    assert safety_reason(pre, (ROOT/'run/TRIPPED').exists()) is None, pre
    assert max(pre[k] for k in ('edge','junction','hbm')) < 60, pre
    # Fail before creating the container if telemetry output or container start are unavailable.
    try:
        with open(str(prefix)+'.telemetry.jsonl','w'): pass
    except OSError as ex:
        raise RuntimeError('telemetry output unavailable: '+repr(ex))
    start_check = docker('start', '--help')
    assert start_check.returncode == 0, 'sudo docker start unavailable: '+start_check.stderr
    # Never pull an image or create a container after monitoring has started.
    create_cmd = cmd.copy(); create_cmd[3] = 'create'; create_cmd[4:4] = ['--pull', 'never']
    try:
        made = subprocess.run(create_cmd, capture_output=True, text=True, timeout=60)
        if made.returncode != 0: raise RuntimeError('container create failed: '+made.stderr)
        created = True
        with open(str(prefix)+'.log','w') as log:
            proc = subprocess.Popen(['sudo','-n','docker','start','--attach',a.name], stdout=log, stderr=subprocess.STDOUT)
            monitor_thread = threading.Thread(target=monitor, daemon=True)
            monitor_thread.start()
            while True:
                if proc.poll() is not None: raise RuntimeError('engine exited before readiness')
                if tripped.is_set(): raise RuntimeError(state['outcome'])
                try:
                    api('/health'); break
                except (urllib.error.URLError, TimeoutError, ConnectionError): time.sleep(1)
            model = api('/v1/models')['data'][0]['id']
            state['phase'] = 'generation'
            expected = {'max_retries':7,'queue_capacity':1536,'full_page':[20,30,40],'partial_page':[50],'zero_size':[]}
            body = {'model':model,'messages':[{'role':'user','content':'Return only this exact JSON object: '+json.dumps(expected)}],
                    'max_tokens':512,'temperature':0,'stream':False}
            started = time.monotonic()
            response = api('/v1/chat/completions', body, timeout=min(a.deadline,600))
            state['request_wall_s'] = time.monotonic()-started
            Path(str(prefix)+'.response.json').write_text(json.dumps(response,indent=2)+'\n')
            choice = response['choices'][0]
            got = json.loads(choice['message'].get('content') or '')
            if got != expected or choice['finish_reason'] != 'stop': raise RuntimeError('JSON echo/termination smoke failed')
            with lock:
                if tripped.is_set(): raise RuntimeError(state['outcome'])
                state['outcome'] = 'smoke_pass'
            print('VLLM_SMOKE_JSON_PASS',json.dumps(response.get('usage',{})),flush=True)
    except BaseException as ex:
        with lock:
            if not tripped.is_set(): state['outcome'] = repr(ex)
        print('VLLM_TRIAL_FAILURE',repr(ex),flush=True)
    finally:
        # Once cleanup starts, further interrupts must not abort removal or summary writing.
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            try: signal.signal(sig, signal.SIG_IGN)
            except (ValueError, RuntimeError): pass
        # create may have succeeded server-side even if its client was interrupted.
        gone = remove_container(a.name)
        state['container_absent'] = gone
        if proc is not None:
            try: state['returncode'] = proc.wait(timeout=20)
            except subprocess.TimeoutExpired: state['returncode'] = 'client did not exit'
        if gone:
            stop.set()
            if monitor_thread is not None: monitor_thread.join(timeout=25)
        else:
            state['outcome'] = 'UNRESOLVED: container removal not confirmed'
            print(state['outcome'],flush=True)
        state['elapsed_s'] = time.time()-state['started']
        state['samples'] = len(samples)
        state['peaks'] = {k:max(s[k] for s in samples) for k in ('edge','junction','hbm','power','vram_mib')} if samples else {}
        Path(str(prefix)+'.summary.json').write_text(json.dumps(state,indent=2)+'\n')
        print('VLLM_TRIAL_RESULT',json.dumps(state),flush=True)
    return 0 if state['outcome']=='smoke_pass' and state['container_absent'] and not tripped.is_set() else 1

if __name__ == '__main__':
    raise SystemExit(main())
