#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Bind a successful TP3 startup to the reviewed publisher's last cool sample."""
import hashlib
from pulse import guard, single

BASE='cd433de4debedffadca5293673b1b2bc9bb0a147b315c630d56378ad7a223798'

def clocked():
    src=guard()
    if hashlib.sha256(src).hexdigest()!=BASE:
        raise ValueError('unknown supervisor revision')
    # No extra I/O before launch. The child already has a watchdog. Failure
    # to publish this one line goes through the supervisor's kill/reap path.
    text=single(src.decode(),'''        child = subprocess.Popen(command, start_new_session=True, env=env)
        sent = False
        try:
            while child.poll() is None:''',r'''        launch_before = time.monotonic_ns()
        if not (0 <= launch_before - monitor.last_sample_ns <= 500_000_000):
            raise RuntimeError('invalid child launch interval')
        child = subprocess.Popen(command, start_new_session=True, env=env)
        sent = False
        try:
            launch_after = time.monotonic_ns()
            if not (launch_before <= launch_after <= monitor.last_sample_ns + 500_000_000):
                raise RuntimeError('late supervised child launch')
            marker = (f'HY41CHILD {monitor.sequence-1} {monitor.last_sample_ns} '
                      f'{launch_before} {launch_after} {child.pid}\n').encode()
            if os.write(2, marker) != len(marker):
                raise RuntimeError('incomplete child launch evidence')
            while child.poll() is None:''')
    return text.encode()

def split():
    """Keep arbitrary child diagnostics off the heartbeat producer's fd."""
    src=clocked()
    if hashlib.sha256(src).hexdigest()!='90393b72611897e59093a703a0a6ffbac1215770c7cf3d10a85cb7f127ce0299':
        raise ValueError('unknown timing supervisor')
    text=single(src.decode(),'def supervise(command):',r'''def native_log(native):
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


def supervise(command):''')
    text=single(text,'socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as errors:',
               'socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as errors, '
               'tempfile.TemporaryFile(dir=HERE.parents[3],buffering=0) as native:')
    text=single(text,'child = subprocess.Popen(command, start_new_session=True, env=env)',
                'child = subprocess.Popen(command, start_new_session=True, env=env, stderr=native)')
    peak="            print('peak HBM, junction, VrMem1 raw', monitor.peaks, file=sys.stderr)"
    text=single(text,peak,peak[:-1]+', flush=True)\n            native_log(native)')
    return text.encode()

def paired():
    """Wait for the independent watcher's publication before acquiring one pair."""
    src=split()
    if hashlib.sha256(src).hexdigest()!='bc3ca9b5bd623522b35c07eb82b2b74c0895cf77c0470fc9643ee2183537c3b9':
        raise ValueError('unknown split supervisor')
    text=single(src.decode(),'def read_root(path):',r'''def version(st):
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns)


def read_root(path, expected):''')
    text=single(text,'        data = f.read(1025)',r'''        if version(st) != expected:
            raise RuntimeError(f'watcher file replaced before acquisition {path}')
        data = f.read(1025)
        if version(os.fstat(f.fileno())) != expected:
            raise RuntimeError(f'watcher file changed during acquisition {path}')''')
    text=single(text,'class Watch:',r'''def stable_watcher_inputs(root, started, interlocks):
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

    before = available()
    while True:
        time.sleep(.002)
        interlocks()
        after = available()
        if not (0 <= time.monotonic_ns() - started <= 80_000_000):
            raise RuntimeError('watcher publication did not settle')
        if after is not None and before == after:
            break
        before = after
    scalar = read_root(paths[0], after[0])
    devices = read_root(paths[1], after[1])
    if available() != after:
        raise RuntimeError('watcher pair changed during acquisition')
    if not (0 <= time.monotonic_ns() - started <= 80_000_000):
        raise RuntimeError('late watcher pair acquisition')
    interlocks()
    return scalar, devices


class Watch:''')
    text=single(text,"""        action = self.sample(self.uid, read_root(self.root/'vrmem1'),
                             read_root(self.root/'vrmem1.devices'), values)""",
                """        scalar, devices = stable_watcher_inputs(self.root, t, self.interlocks)
        action = self.sample(self.uid, scalar, devices, values)""")
    text=single(text,"raise RuntimeError(f'unsafe or invalid readings {list(values)}')",
                """raise RuntimeError(f'unsafe or invalid readings {list(values)} action={action} '
                               f'scalar={scalar!r} devices={devices!r} elapsed_ns={time.monotonic_ns()-t}')""")
    return text.encode()

if __name__=='__main__':
    print(hashlib.sha256(paired()).hexdigest())
