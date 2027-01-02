#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""TP3 supervisor. The independent watcher and gpuq remain authoritative."""
import ctypes
import os
from pathlib import Path
import select
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def version(st):
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns)


def pair_reader():
    import hashlib
    path = HERE / 'pair.so'
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != '048ad282a027ed33432868767676f6ae120d945bebd22c6125883527c5962b6d':
        raise ValueError('wrong sensor transport')
    acquire = ctypes.CDLL(str(path)).hy41_pair
    acquire.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
                        ctypes.POINTER(ctypes.c_char), ctypes.POINTER(ctypes.c_char)]
    acquire.restype = ctypes.c_int
    return acquire


def stable_watcher_inputs(root, started, interlocks, acquire):
    # vrmem1_watch.py writes .devices then the scalar, each via fsync and
    # rename. Do not start a sample between those publishes. Wait only on
    # writer metadata. Never repeat a sensor read, substitute a value or
    # permit a failed pair. The wait counts against the same sample clock.
    paths = (root/'vrmem1', root/'vrmem1.devices')
    def available():
        rows = []
        for path in paths:
            st = path.lstat()
            if st.st_uid or st.st_mode & 0o022 or not stat.S_ISREG(st.st_mode):
                raise ValueError(f'untrusted telemetry {path}')
            rows.append(version(st))
        for name in ('vrmem1.devices.tmp', 'vrmem1.tmp'):
            try:
                (root/name).lstat()
            except FileNotFoundError:
                continue
            return None
        return tuple(rows)

    one = ctypes.create_string_buffer(1025)
    both = ctypes.create_string_buffer(1025)
    directory = os.fsencode(root)
    while True:
        before = available()
        time.sleep(.002)
        interlocks()
        elapsed = time.monotonic_ns() - started
        if not (0 <= elapsed <= 80_000_000):
            raise RuntimeError('watcher publication did not settle')
        if before is None:
            continue
        # The writer often publishes one .devices record per card before
        # the scalar. Avoid the brief gaps between those renames. This is
        # a scheduling hint only. The monotonic deadline never moves.
        scalar, devices = before[0][3], before[1][3]
        if (elapsed < 54_000_000 and devices > scalar and
                0 <= time.time_ns() - devices < 14_000_000):
            continue
        identity = (ctypes.c_uint64*8)(*before[0], *before[1])
        code = acquire(directory, identity, started, one, both)
        if code == 10:
            # Only a pre-open second scan can return pending. No bytes
            # from either sensor have been opened, read or evaluated.
            interlocks()
            continue
        if code != 0:
            raise RuntimeError(f'watcher pair acquisition failed at stage {code}')
        if not (elapsed <= time.monotonic_ns() - started <= 80_000_000):
            raise RuntimeError('late watcher pair acquisition')
        interlocks()
        return one.value, both.value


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
        if trip not in (128, 133, 135):
            raise RuntimeError('unrecognized independent watcher setting')
        print('watcher trip', trip, 'local stop 135', file=sys.stderr, flush=True)
        self.uid = argv[argv.index(b'--uid')+1]
        if self.uid != (HERE/'watch.uid').read_bytes().strip():
            raise RuntimeError('watcher UID differs from the deployment pin')
        script, = [Path(os.fsdecode(a)) for a in argv if a.endswith(b'/vrmem1_watch.py')]
        self.root = script.parent.parent / 'run'
        self.acquire = pair_reader()
        self.sample = ctypes.CDLL(str(HERE / 'watch.so')).sample
        self.sample.argtypes = [ctypes.c_char_p] * 3 + [ctypes.POINTER(ctypes.c_int)]
        self.limits = int(os.getenv('GUARD_MEM', 75)), min(95, int(os.getenv('GUARD_JUNCTION', 95))), 135
        if not (0 < self.limits[0] <= 75 and 0 < self.limits[1] <= 95):
            raise ValueError('invalid thermal limits')
        self.peaks = [0]*3
        self.paused = False
        self.last_sample_ns = None
        self.sequence = 0
        self.report_samples = False
        self.project = Path('/srv/dev/projects/hy41-flash')

    def interlocks(self):
        for flag in (self.project / 'CARDS_DOWN', self.project / 'prod/work/NO-CARDS',
                     self.root / 'TRIPPED'):
            try:
                flag.lstat()
            except FileNotFoundError:
                continue
            raise RuntimeError(f'HY41 stop flag {flag}')
        if self.poll.poll(0):
            raise RuntimeError('watcher down')

    def publish(self, path):
        self.interlocks()
        t = time.monotonic_ns()
        values = (ctypes.c_int * 3)()
        scalar, devices = stable_watcher_inputs(self.root, t, self.interlocks, self.acquire)
        action = self.sample(self.uid, scalar, devices, values)
        self.peaks = list(map(max, self.peaks, values))
        if (action not in (0, 1) or any(v <= 0 or v >= limit for v, limit in zip(values, self.limits))
                or time.monotonic_ns()-t > 500_000_000 or self.poll.poll(0)):
            raise RuntimeError(f'unsafe or invalid readings {list(values)} action={action} '
                               f'scalar={scalar!r} devices={devices!r} elapsed_ns={time.monotonic_ns()-t}')
        self.interlocks()
        if self.paused != bool(action):
            print('thermal', 'pause' if action else 'resume', t, list(values), file=sys.stderr, flush=True)
            self.paused = bool(action)
        tmp = path.with_suffix('.next')
        with open(tmp, 'x', opener=lambda p,flags: os.open(p,flags | os.O_NOFOLLOW,0o600)) as f:
            # Explicitly pending (0600) until THIS inode has passed the
            # post-rename deadline, continuity and stop checks. Never reuse
            # an inode still held by a reader. Unconfirmed files grant nothing.
            os.fchmod(f.fileno(),0o600)
            print(*values, action, t, file=f)
            f.flush()
            def verify(stage):
                self.interlocks()
                now = time.monotonic_ns()
                if now < t or now - t > 500_000_000:
                    raise RuntimeError(f'late thermal frame {stage} sample={t} now={now}')
                if self.last_sample_ns is not None and (
                        t <= self.last_sample_ns or now - self.last_sample_ns > 750_000_000):
                    raise RuntimeError(f'thermal publication gap {stage} prev={self.last_sample_ns} now={now}')
                return now
            verify('before rename')
            tmp.replace(path)
            verify('after rename')
            os.fchmod(f.fileno(),0o400)
        written = verify('after commit')
        self.last_sample_ns = t
        if self.report_samples:
            record = f'HY41PULSE {self.sequence} {t} {written} {values[0]} {values[1]} {values[2]} {action}\n'.encode()
            if os.write(2,record) != len(record):
                raise RuntimeError('incomplete thermal evidence')
            self.sequence += 1
        self.interlocks()
        return values[0] <= 64 and values[2] <= 126 and not action


def native_log(native):
    # Called after wait, before handing control back to the outer supervisor.
    # A C library can emit one line in many writes, especially for KFD logs.
    import hashlib
    size=native.seek(0,os.SEEK_END)
    if not 0 <= size <= 32<<20:
        raise RuntimeError('oversized child diagnostics')
    native.seek(0)
    body=native.read(size)
    if len(body)!=size or native.read(1) or (size and body[-1:]!=b'\n'):
        raise RuntimeError('incomplete child diagnostics')
    proof=(f'HY41NATIVE {size} {hashlib.sha256(body).hexdigest()}\n').encode()
    if os.write(2,proof)!=len(proof) or os.write(2,body)!=size:
        raise RuntimeError('short child diagnostics write')


def supervise(command):
    if os.getenv('GPUQ_CARDS') != '0,1,2' or not os.getenv('GPUQ_JOB_ID'):
        raise RuntimeError('HY41 requires a TP3 reservation')
    subprocess.run(['gpuq', 'verify'], check=True, timeout=5)
    if int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:'))) < 24*1024*1024:
        raise RuntimeError('need 24 GiB host RAM')
    monitor = Watch()
    monitor.report_samples = True
    with tempfile.TemporaryDirectory(prefix='hy41-') as tmp, socket.socket(
            socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as errors, tempfile.TemporaryFile(dir=HERE,buffering=0) as native:
        name = 'hy41-' + os.urandom(16).hex()
        errors.bind(bytes(1) + name.encode())
        path = Path(tmp)/'heat'
        deadline = time.monotonic()+120
        while not monitor.publish(path):
            if time.monotonic() >= deadline:
                return 76
            time.sleep(.2)
        asked = []
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: asked.append(time.monotonic()))
        env = dict(os.environ, HY41_HEAT=str(path), HY41_PULSE_SOCKET=name)
        monitor.interlocks()
        if not (0 <= time.monotonic_ns() - monitor.last_sample_ns <= 500_000_000):
            raise RuntimeError('stale thermal frame before launch')
        if asked:
            return 75
        launch_before = time.monotonic_ns()
        if not (0 <= launch_before - monitor.last_sample_ns <= 500_000_000):
            raise RuntimeError('invalid child launch interval')
        child = subprocess.Popen(command, start_new_session=True, env=env, stderr=native)
        sent = False
        try:
            launch_after = time.monotonic_ns()
            if not (launch_before <= launch_after <= monitor.last_sample_ns + 500_000_000):
                raise RuntimeError('late supervised child launch')
            marker = (f'HY41CHILD {monitor.sequence-1} {monitor.last_sample_ns} '
                      f'{launch_before} {launch_after} {child.pid}\n').encode()
            if os.write(2, marker) != len(marker):
                raise RuntimeError('incomplete child launch evidence')
            while child.poll() is None:
                sample_start = time.monotonic()
                monitor.publish(path)
                if asked:
                    if time.monotonic()-asked[0] > 3:
                        return 75
                    if not sent:
                        os.killpg(child.pid, signal.SIGINT)
                        sent = True
                delay = .15 - (time.monotonic() - sample_start)
                if delay > 0:
                    time.sleep(delay)
            return child.returncode
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            path.unlink(missing_ok=True)
            # No blocking stderr on either native failure path. The parent
            # alone drains any best-effort diagnostic after the group exits.
            for _ in range(2):
                try:
                    record = errors.recv(256)
                except BlockingIOError:
                    break
                if record.startswith(b'HY41PULSE_FAILURE '):
                    os.write(2, record)
            print('peak HBM, junction, VrMem1 raw', monitor.peaks, file=sys.stderr, flush=True)
            native_log(native)


if __name__ == '__main__':
    try:
        sys.exit(supervise(sys.argv[1:]))
    except (OSError, RuntimeError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        print('HY41 guard refusal', exc, file=sys.stderr)
        sys.exit(75)
