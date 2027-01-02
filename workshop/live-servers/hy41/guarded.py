#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""TP3 supervisor. The independent watcher and gpuq remain authoritative."""
import ctypes
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def read_root(path):
    with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as f:
        st = os.fstat(f.fileno())
        if st.st_uid or st.st_mode & 0o022 or not stat.S_ISREG(st.st_mode):
            raise ValueError(f'untrusted telemetry {path}')
        data = f.read(1025)
        if not data or len(data) > 1024 or b'\0' in data:
            raise ValueError(f'invalid telemetry {path}')
        return data


class Watch:
    def __init__(self):
        pid = int(subprocess.check_output(
            ['systemctl', 'show', '-p', 'MainPID', '--value', 'mi50-vrmem1-watch.service'],
            timeout=2))
        if pid <= 1:
            raise RuntimeError('watcher is down')
        self.fd = os.pidfd_open(pid)
        self.poll = select.poll()
        self.poll.register(self.fd, select.POLLIN)
        argv = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        if argv.count(b'--uid') != 1 or argv.count(b'--trip') != 1 :
            raise RuntimeError('unknown watcher policy')
        # Read the service configuration without changing it. The private
        # supervisor independently enforces raw 126, including when a host
        # has already moved the external backstop to the 133 configuration.
        trip = int(argv[argv.index(b'--trip')+1])
        if trip not in (128, 133):
            raise RuntimeError('unrecognized independent watcher setting')
        print('watcher trip', trip, 'local stop 133', file=sys.stderr, flush=True)
        self.uid = argv[argv.index(b'--uid')+1]
        if self.uid != (HERE/'watch.uid').read_bytes().strip():
            raise RuntimeError('watcher UID differs from the deployment pin')
        script, = [Path(os.fsdecode(a)) for a in argv if a.endswith(b'/vrmem1_watch.py')]
        self.root = script.parent.parent / 'run'
        self.sample = ctypes.CDLL(str(HERE / 'watch.so')).sample
        self.sample.argtypes = [ctypes.c_char_p] * 3 + [ctypes.POINTER(ctypes.c_int)]
        self.limits = int(os.getenv('GUARD_MEM', 75)), min(95, int(os.getenv('GUARD_JUNCTION', 95))), 133
        if not (0 < self.limits[0] <= 75 and 0 < self.limits[1] <= 95):
            raise ValueError('invalid thermal limits')
        self.peaks = [0]*3
        self.paused = False
        self.project = Path('/srv/dev/projects/hy41-flash')

    def publish(self, path):
        if any(os.path.lexists(self.project / name) for name in ('CARDS_DOWN','prod/work/NO-CARDS')):
            raise RuntimeError('HY41 project stop flag')
        if self.poll.poll(0) or os.path.lexists(self.root / 'TRIPPED'):
            raise RuntimeError('watcher down or TRIPPED')
        t = time.monotonic_ns()
        values = (ctypes.c_int * 3)()
        action = self.sample(self.uid, read_root(self.root/'vrmem1'),
                             read_root(self.root/'vrmem1.devices'), values)
        self.peaks = list(map(max, self.peaks, values))
        if (action not in (0, 1) or any(v <= 0 or v >= limit for v, limit in zip(values, self.limits))
                or os.path.lexists(self.root / 'TRIPPED')
                or time.monotonic_ns()-t > 500_000_000 or self.poll.poll(0)):
            raise RuntimeError(f'unsafe or invalid readings {list(values)}')
        if self.paused != bool(action):
            print('thermal', 'pause' if action else 'resume', t, list(values), file=sys.stderr, flush=True)
            self.paused = bool(action)
        tmp = path.with_suffix('.next')
        with open(tmp, 'x', opener=lambda p,flags: os.open(p,flags | os.O_NOFOLLOW,0o600)) as f:
            print(*values, action, t, file=f)
        tmp.replace(path)
        return values[0] <= 64 and values[1] <= 78 and values[2] <= 126 and not action


def supervise(command):
    if os.getenv('GPUQ_CARDS') != '0,1,2' or not os.getenv('GPUQ_JOB_ID'):
        raise RuntimeError('HY41 requires a TP3 reservation')
    subprocess.run(['gpuq', 'verify'], check=True, timeout=5)
    if int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:'))) < 24*1024*1024:
        raise RuntimeError('need 24 GiB host RAM')
    monitor = Watch()
    with tempfile.TemporaryDirectory(prefix='hy41-') as tmp:
        path = Path(tmp)/'heat'
        deadline = time.monotonic()+120
        while not monitor.publish(path):
            if time.monotonic() >= deadline:
                return 76
            time.sleep(.2)
        asked = []
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: asked.append(time.monotonic()))
        if asked:
            return 75
        child = subprocess.Popen(command, start_new_session=True,
                                 env=dict(os.environ, HY41_HEAT=str(path)))
        sent = False
        try:
            while child.poll() is None:
                monitor.publish(path)
                if asked:
                    if time.monotonic()-asked[0] > 3:
                        return 75
                    if not sent:
                        os.killpg(child.pid, signal.SIGINT)
                        sent = True
                time.sleep(.15)
            return child.returncode
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            path.unlink(missing_ok=True)
            print('peak HBM, junction, VrMem1 raw', monitor.peaks, file=sys.stderr)


if __name__ == '__main__':
    try:
        sys.exit(supervise(sys.argv[1:]))
    except (OSError, RuntimeError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        print('HY41 guard refusal', exc, file=sys.stderr)
        sys.exit(75)
