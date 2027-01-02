#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Additional heartbeat diagnostics for the pinned HY41 supervisor and native host."""
import hashlib
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
GUARD='36cccc3c9fc3ce2d78881dcb9db0d3a80a8ca8112fc9a0b532b72323a2ef6253'
FRAME='af252c76b456d1fb698de8b345866356ee57b13632375996a8894f9e2e53ab0e'


def single(text,before,after):
    if text.count(before)!=1:raise ValueError('unknown heartbeat source revision')
    return text.replace(before,after)


def guard():
    path=BASE/'guarded.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=GUARD:
        raise ValueError('different base guard')
    s=single(path.read_text(),'import signal','import signal\nimport socket')
    s=single(s,'        self.paused = False','''        self.paused = False
        self.last_sample_ns = None
        self.sequence = 0
        self.report_samples = False''')
    s=single(s,'''    def publish(self, path):
        if any(os.path.lexists(self.project / name) for name in ('CARDS_DOWN','prod/work/NO-CARDS')):
            raise RuntimeError('HY41 project stop flag')
        if self.poll.poll(0) or os.path.lexists(self.root / 'TRIPPED'):
            raise RuntimeError('watcher down or TRIPPED')''','''    def interlocks(self):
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
        self.interlocks()''')
    s=single(s,"                or os.path.lexists(self.root / 'TRIPPED')\n",'')
    s=single(s,'        if self.paused != bool(action):','''        self.interlocks()
        if self.paused != bool(action):''')
    s=single(s,'''            print(*values, action, t, file=f)
        tmp.replace(path)''',r'''            # Explicitly pending (0600) until THIS inode has passed the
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
        self.interlocks()''')
    s=single(s,"    with tempfile.TemporaryDirectory(prefix='hy41-') as tmp:",'''    monitor.report_samples = True
    with tempfile.TemporaryDirectory(prefix='hy41-') as tmp, socket.socket(
            socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as errors:
        name = 'hy41-' + os.urandom(16).hex()
        errors.bind(bytes(1) + name.encode())''')
    s=single(s,'''        if asked:
            return 75
        child = subprocess.Popen(command, start_new_session=True,
                                 env=dict(os.environ, HY41_HEAT=str(path)))''','''        env = dict(os.environ, HY41_HEAT=str(path), HY41_PULSE_SOCKET=name)
        monitor.interlocks()
        if not (0 <= time.monotonic_ns() - monitor.last_sample_ns <= 500_000_000):
            raise RuntimeError('stale thermal frame before launch')
        if asked:
            return 75
        child = subprocess.Popen(command, start_new_session=True, env=env)''')
    s=single(s,'                monitor.publish(path)','''                sample_start = time.monotonic()
                monitor.publish(path)''')
    s=single(s,'                time.sleep(.15)','''                delay = .15 - (time.monotonic() - sample_start)
                if delay > 0:
                    time.sleep(delay)''')
    s=single(s,"            path.unlink(missing_ok=True)",'''            path.unlink(missing_ok=True)
            # No blocking stderr on either native failure path. The parent
            # alone drains any best-effort diagnostic after the group exits.
            for _ in range(2):
                try:
                    record = errors.recv(256)
                except BlockingIOError:
                    break
                if record.startswith(b'HY41PULSE_FAILURE '):
                    os.write(2, record)''')
    return s.encode()


def native(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=FRAME:
        raise ValueError('different native heartbeat')
    s=single(path.read_text(),'namespace hy41_heat {',
             (HERE/'dispatch.hpp').read_text()+'\nnamespace hy41_heat {')
    s=single(s,'int& vr, int& pause) {',
             'int& vr, int& pause, bool owner = true, bool* retired = nullptr) {')
    s=single(s,'read(path,0,m,j,vr,p)','read(path,0,m,j,vr,p,false)')
    s=single(s,'    if (!path) return false;',r'''    const bool live = now == 0;
    const auto started = live ? nanos() : now;
    const auto fault = [&](const char* reason, int err=0, long long stamp=0) {
        if (live) report_fault(reason,err,started,stamp,owner);
        return false;
    };
    if (!path) return fault("path");''')
    s=single(s,'    if (fd < 0) return false;','    if (fd < 0) return fault("open",errno);')
    s=single(s,'''    bool ok = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == ::geteuid()
              && !(st.st_mode & 0022) && st.st_size > 0 && st.st_size < (off_t)sizeof(buf);''',
        '''    // A regular file in mode 0600 is an explicit PREPARE state.
    // Wait on that descriptor only, never on a failed open, metadata check
    // or read. No pending state authorizes a dispatch or renews a deadline.
    for (;;) {
        if (::fstat(fd,&st)) {
            const int error=errno;
            ::close(fd);
            return fault("metadata",error);
        }
        if (!live || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
            (st.st_mode & 07777) != 0600) break;
        if (nanos()-started > 10000000LL) {
            ::close(fd);
            return fault("unconfirmed");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    const bool ok = S_ISREG(st.st_mode) && st.st_uid == ::geteuid()
              && (st.st_mode & 07777) == 0400 && st.st_size > 0 && st.st_size < (off_t)sizeof(buf);''')
    s=single(s,'    if (::close(fd) != 0 || !ok || len != st.st_size) return false;',
        '''    const int read_errno = len < 0 ? errno : 0;
    struct stat after{};
    const int metadata_error = ok && len == st.st_size && ::fstat(fd,&after) ? errno : 0;
    if (::close(fd) != 0) return fault("close",errno);
    if (!ok) return fault("file");
    if (len != st.st_size) return fault("read",read_errno);
    if (metadata_error) return fault("metadata",metadata_error);
    if (st.st_mode!=after.st_mode || st.st_size!=after.st_size || st.st_uid!=after.st_uid ||
        after.st_nlink>1) return fault("changed");''')
    s=single(s,'|| !number(t,true)) return false;','|| !number(t,true)) return fault("parse");')
    s=single(s,'''    return
           m > 0 && m < 72 && j > 0 && j < 81 && vr > 0 && vr < 126 &&
           (pause == 0 || pause == 1) && t > 0 && t <= now && now-t <= 750000000LL;''',
        '''    if (!(m > 0 && m < 72 && j > 0 && j < 81 && vr > 0 && vr < 126))
        return fault("limits",0,t);
    if (pause != 0 && pause != 1) return fault("pause",0,t);
    if (t <= 0 || t > now) return fault("timestamp",0,t);
    if (now-t > 750000000LL) return fault("stale",0,t);
    // A validated but unlinked inode lost a race with a publication.
    // It may not advance observed_sample or release the owner. Only a
    // successful, unexpired read is eligible for this handoff. An older
    // timestamp on a still-linked inode is a rollback, never a handoff.
    if (live && after.st_nlink == 0) {
        const auto seen=observed_sample.load(std::memory_order_relaxed);
        if (seen && now-seen>750000000LL) return fault("gap",0,t);
        if (owner && !retired) return fault("retired",0,t);
        if (retired) *retired=true;
        return true;
    }
    if (live && !covered(now,t)) return fault("gap",0,t);
    return true;''')
    s=single(s,'        if (!read(path, 0, m, j, vr, pause)) {',
             '''        bool retired = false;
        if (!read(path, 0, m, j, vr, pause, true, &retired)) {''')
    s=single(s,'        if (!pause && (paused ?', '''        if (retired) continue;
        if (!pause && (paused ?''')
    s=single(s,'    static const char* path = std::getenv("HY41_HEAT");',
             '    connect_diagnostic();\n    static const char* path = std::getenv("HY41_HEAT");')
    s=single(s,r'''            std::fputs("HY41 thermal heartbeat missing, stale or unsafe\n", stderr);
''','')
    path.write_text(s)


if __name__=='__main__':
    source,dest=map(Path,sys.argv[1:])
    native(source/'core/heat_frame.hpp')
    with dest.open('xb') as f:f.write(guard())
