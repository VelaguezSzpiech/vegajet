"""One card.sh call only. No queue entry point in a granted worker."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import select
import signal
import socket
import subprocess as sp
import sys
import time
import urllib.request

HERE = Path(__file__).resolve()
SRC = HERE.parents[2]
ROOT = Path(os.environ.get('DEV_PROJECTS', SRC.parents[2])) / 'hy41-flash'
WORK = ROOT / 'spd/work'
SPRINT = ROOT / 'sprint-1227b'
ADMIT = SPRINT / 'ADMIT'
CUTOFF = 1798393856
LEASE = 180
CASES = {'short': 30, 'needle8': 52, 'mri-short': 20, 'prefix': 44, 'omp24': 80, 'deep': 38}


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def admission():
    require(ADMIT.is_file() and not ADMIT.is_symlink() and ADMIT.stat().st_size, 'no ADMIT')
    require(not any(p.exists() for p in (ROOT / 'CARDS_DOWN', WORK / 'NO-CARDS', SPRINT / 'STOP')), 'cards stopped')


def check_queue(status):
    require(status.get('mode') == 'managed' and status.get('jobs') == []
            and status.get('queue_clear_cards') == [0, 1, 2], 'queue busy or unknown')


def validate(cards, used, ras, available, swap, cold):
    require([c['id'] for c in cards] == [0, 1, 2] and len(used) == 3, 'missing card')
    for c, mib in zip(cards, used):
        require(0 < c['junction'] < 80 and 0 < c['memory'] < 72, 'temperature')
        require(0 <= mib and mib + 1 <= 30.2 * 1024, 'VRAM')  # helper floors to MiB
        if cold:
            require(c['memory'] <= 56 and mib < 512, 'cooldown or drain needed')
    devs = {d for d, _, _ in ras}
    require(len(devs) == 3 and all(ras.get((d, b, 'ue')) == 0 for d in devs
            for b in ('umc', 'gfx', 'mmhub', 'sdma')) and all(ras.get((d, 'umc', 'de')) == 0 for d in devs)
            and not any(v for (_, _, k), v in ras.items() if k in ('ue', 'de')), 'RAS')
    require(available >= (24 if cold else 4) * 1024**2 and swap == 0, 'RAM or VmSwap')


def swap_kib(pid, status):
    match = re.search(r'^VmSwap:\s+(\d+) kB$', status, re.M)
    if match:
        return int(match[1])
    # Linux drops mm (and VmSwap) before a dying process becomes a zombie.
    # Only a kernel-confirmed exit exempts it. Never default a live process to zero.
    try:
        fd = os.pidfd_open(int(pid))
    except ProcessLookupError:
        return None
    try:
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        require(any(events & select.POLLIN for _, events in poll.poll(20)), f'missing VmSwap for live pid {pid}')
        return None
    finally:
        os.close(fd)


def tree_swap(pid):
    proc = Path('/proc') / str(pid)
    status = (proc / 'status').read_text()
    total = swap_kib(pid, status)
    if total is None:
        return 0
    for task in (proc / 'task').iterdir():
        try:
            children = (task / 'children').read_text().split()
        except FileNotFoundError:
            if task.exists():
                raise
            continue
        for child in children:
            try:
                total += tree_swap(child)
            except FileNotFoundError:
                if (Path('/proc') / child).exists():
                    raise
    return total


def sensors():
    require('GPUQ_SYSFS_ROOT' not in os.environ, 'test telemetry not allowed')
    web = runpy.run_path(str(ROOT.parent / 'gpuq-web/server.py'))
    q = runpy.run_path(str(SRC / 'tools/gpuq_card_subset.py'))

    def sample(cold=False):
        admission()
        ram = int(re.search(r'^MemAvailable:\s+(\d+) kB', Path('/proc/meminfo').read_text(), re.M)[1])
        cards, used = web['cards'](), q['_vram_mib']()
        validate(cards, used, q['ras_snapshot'](), ram, tree_swap(os.getpid()), cold)
        return used
    return sample


def bundle(path):
    data = json.loads(path.read_text())
    require(data['case'] in CASES and re.fullmatch('[a-zA-Z0-9_.-]+', data['name']), 'invalid case/name')
    live = Path(data['live']).resolve(strict=True)
    require(sha(live / 'live.sha256') == data['sha256'] and sha(live / 'hy41_flash') == data['engine'], 'candidate changed')
    require((live / 'COMMIT').read_text().strip() == data['commit'] and re.fullmatch('[0-9a-f]{40}', data['commit']), 'commit')
    require(b'VJ_VA_SLIDE' in (live / 'hy41_flash').read_bytes(), 'slide missing')
    if 'proof' in data:
        require(re.fullmatch(r'[a-z0-9_][a-z0-9_-]*(?:,[a-z0-9_][a-z0-9_-]*)*', data['proof']) and data['case'] == 'needle8', 'invalid proof or speed case')
    return data, live


def preflight(path, env, now):
    require(not any(k in env for k in ('GPUQ_CARDS', 'GPUQ_JOB_ID', 'PYTEST_XDIST_WORKER')), 'nested or parallel')
    admission()
    data, live = bundle(path)
    require(now + LEASE + 60 < CUTOFF, 'cutoff including release')
    # Cold starts seen up to 60s. The OMP client has a separate 78s cap.
    load = 68 if data['case'] == 'omp24' else 95
    require(10 + load + CASES[data['case']] + 15 <= LEASE, 'case too long')
    guard = Path(env['DEV_BULK']) / 'vj-ds41-swarm/live_ds41/08c4a71e/guarded.py'
    require(guard.is_file() and sha(guard) == 'ec8dc8c79a738e3294d6683c1a24173919e633d426f88e39d92ffc430f8da94a'
            and (live / 'guarded.py').is_file(), 'missing guard')
    return data, live, guard


def submit(path):
    path = path.resolve(strict=True)
    with (WORK / 'live.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = sha(path)
        data, live, guard = preflight(path, os.environ, time.time())
        sp.run([live / 'serve.sh', 'check'], check=True, timeout=30)
        sample = sensors()
        sample(True)
        for op in (['explain', '--cards', '0,1,2'], ['status']):
            status = json.loads(sp.check_output(['gpuq', *op], timeout=10))
            check_queue(status)
            if op[0] == 'explain':
                require(status['result'] == 'preflight_passed', 'preflight failed')
        admission()
        require(time.time() + LEASE + 60 < CUTOFF and sha(path) == digest, 'expired or changed')
        gate = ['-m', 'trace' if data['case'] in ('mri-short', 'omp24') else 'exact']
        desc = 'Checks Hy4.1 Flash answers and prompt reuse against the installed reference.'
        if data['case'] == 'deep':
            desc = 'Checks Hy4.1 Flash launches and suffix outputs at synthetic 64K to 1M positions, not recall or speed.'
        if data['case'] == 'omp24':
            desc = 'Checks a real local read-only coding task with Hy4.1 Flash, tools and 24K tokens of project context.'
        if 'proof' in data:
            gate = ['-p', data['proof']]
            desc = 'Compares Hy4.1 Flash speed and exact answers on the same 8K notes and follow-up story.'
        cmd = [ROOT / 'card.sh', '-c', '0,1,2', '-t', str(LEASE), '-d', desc, *gate, data['name'], '--',
               'env', 'GUARD_JUNCTION=80', 'GUARD_MEM=72', 'python3', '-B', guard,
               'python3', '-B', HERE, path, digest, '--mod', live / 'mod', '--mod', live / 'pmod']
        if data['case'] == 'deep':
            from deep import cases
            cases(Path(os.environ['DEV_BULK']) / 'builds/hy41/s1227b/spd/deep')
            cmd.append(live / 'hy41_flash')  # include the CLI binary in card.sh's slide check
        sp.run(cmd, check=True, cwd=SRC, env=dict(os.environ, VJ_LANE='spd'))
        log = WORK / 'cards' / (data['name'] + '.log')
        require('SPRINT PASS ' + digest in log.read_text(), 'missing verdict')
        if data['case'] == 'needle8' and data['name'] != 'A-needle8-01':
            from compare import compare
            compare(WORK / 'cards/A-needle8-01.log', log, 3)
        if data['case'] == 'deep':
            from deep import outputs
            result = outputs(log)
            if data.get('merged'):
                require(outputs(WORK / 'cards/A-deep.log') == result, 'synthetic suffix mismatch')
            print('Synthetic suffixes (not recall):', result[1])


def stop(p):
    if p is not None and p.poll() is None:
        os.killpg(p.pid, signal.SIGINT)
        try:
            p.wait(timeout=6)
        except sp.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=3)


def worker(path, digest):
    require(os.getenv('GPUQ_CARDS') == '0,1,2' and os.getenv('GPUQ_JOB_ID') and
            os.getenv('GUARD_JUNCTION') == '80' and os.getenv('GUARD_MEM') == '72', 'grant/guard')
    sp.run(['gpuq', 'verify'], check=True, timeout=5)
    require(sha(path) == digest, 'manifest changed')
    data, live = bundle(path)
    sample = sensors()
    sample(True)
    deadline = min(time.time() + 152, CUTOFF - 30)
    if data['case'] == 'deep':
        import deep
        path = Path(os.environ['DEV_BULK']) / 'builds/hy41/s1227b/spd/deep'
        cmd = deep.command(ROOT, live, path, data.get('merged'), data.get('paired'))
        print('job', os.environ['GPUQ_JOB_ID'], data, flush=True)
        deep.run(cmd, sample, deadline, stop)
        print('SPRINT PASS ' + digest, flush=True)
        return
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = str(sock.getsockname()[1])
    case = data['case']
    runner = [live / 'cert.py', port]
    if case == 'short':
        runner += ['short', ROOT / 'unbound/work/cards/i8ref.log']
    elif case == 'needle8':
        runner += ['needle', '8000']
    elif case == 'prefix':
        runner = [HERE.with_name('prefix_client.py'), port, ROOT / 'ref/work/golden']
    elif case == 'omp24':
        runner = [WORK / 'omp_task.py', port, data['name']]
    else:
        runner = [ROOT / 'prod/study/mri_run.py', port, 'sim']
    server = client = None
    peak = [0] * 3
    print('job', os.environ['GPUQ_JOB_ID'], data, flush=True)
    try:
        flags = ['--prefix-ram'] if case == 'prefix' else []
        server = sp.Popen([live / 'serve.sh', port, '32768', *flags], start_new_session=True)
        while True:
            require(time.time() < deadline and server.poll() is None, 'deadline or server exit')
            peak = list(map(max, peak, sample()))
            if client is None:
                try:
                    with urllib.request.urlopen('http://127.0.0.1:' + port + '/health', timeout=.25) as f:
                        if json.load(f).get('status') == 'ok':
                            require(deadline - time.time() >= CASES[case], 'insufficient time after load')
                            client = sp.Popen(['python3', '-B', *runner], start_new_session=True)
                except OSError:
                    pass
            elif client.poll() is not None:
                require(client.returncode == 0, 'case failed')
                break
            time.sleep(.2)
    finally:
        try:
            stop(client)
        finally:
            stop(server)
        print('VRAM peak MiB (floor)', peak, flush=True)
    sample()
    require(server.returncode == 0, 'server shutdown failed')
    print('SPRINT PASS ' + digest, flush=True)


if __name__ == '__main__':
    worker(Path(sys.argv[1]), sys.argv[2])
