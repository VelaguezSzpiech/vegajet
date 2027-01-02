#!/usr/bin/env python3
"""gpuq-batch: load the model once, run several waiting tests of the same model after one another.

  gpuq-batch --holder "vj_holder --model SHARD1 --place FILE --limit GIB" --max-sec 300 \\
             [--attached-sec 180] [--guard "python3 -B guarded.py"] [--wait 3600] --purpose P --desc D -- TEST...

Every test queues in gpuq by itself, on all three cards. The first one that is granted starts the holder if another
test with the same holder key is waiting, runs its own test and then the others, for at most 10 minutes in total.
A test that is served this way leaves the queue; one that is not keeps its place and runs alone. Only pass programs
that know VJ_HOLDER_SOCK. Interface: ds41-iq1m/clload/work/HOLDER-API.md. A run counts only if the weights were
unchanged after it; otherwise it is repeated alone. Exit code: that of the test, 124 for its time limit.
"""
import argparse, ctypes, fcntl, glob, hashlib, json, os, shlex, shutil, signal, subprocess as sp, sys, threading, time, uuid
from pathlib import Path

BASE = Path(os.environ.get('BATCHQ_DIR') or f'/run/user/{os.getuid()}/gpuq-batch')
GPUQ = os.environ.get('BATCHQ_GPUQ', '/usr/local/bin/gpuq')
BATCH_SEC = int(os.environ.get('BATCHQ_SEC', 600))   # whole batch, including loading, checks and pauses
END_SEC = 25                                             # kept free to stop the holder and empty the cards
LOAD_SEC = 240
VRAM = os.environ.get('BATCHQ_VRAM', '/sys/class/drm/card[0-9]*/device/mem_info_vram_used')
DRAINED = 512 << 20
MISS, ATTACHED, HEAT = 79, 4, (75, 76)                    # HOLDER-API.md; guarded.py: stopped for heat, too warm to start


def die_with_parent():
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)


def publish(path, data):
    """Create path atomically, already locked by this process. None if it exists. The lock ends with the process."""
    tmp = path.with_name(f'.{uuid.uuid4().hex}')
    f = open(tmp, 'w')
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps(data)); f.flush()
    try:
        os.link(tmp, path)
    except FileExistsError:
        f.close(); return None
    finally:
        os.unlink(tmp)
    return f


def alive(path):
    """Is the process that published this file still there?"""
    try:
        with open(path) as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    except FileNotFoundError:
        return False


def write(path, data):
    tmp = path.with_name(f'.{uuid.uuid4().hex}')
    tmp.write_text(json.dumps(data)); tmp.replace(path)


class Ticket:
    def __init__(self, path):
        self.path = Path(path)
        self.run, self.res, self.alone, self.led, self.log = (self.path.with_suffix(s) for s in ('.run', '.res', '.alone', '.led', '.log'))

    def load(self):
        self.__dict__.update(json.loads(self.path.read_text())); return self

    def finish(self, rc, how):
        write(self.res, dict(rc=rc, how=how))


# --- the side of the test's caller ---

def submit(a):
    holder = shlex.split(a.holder)
    p = sp.run([holder[0], '--key', *holder[1:]], capture_output=True, text=True, timeout=120)
    key = next((l.split()[1] for l in p.stdout.splitlines() if l.startswith('KEY ')), None)
    if p.returncode or not key or not key.isalnum():
        sys.exit(f'gpuq-batch: no key from the holder (code {p.returncode}): {p.stderr.strip()[-300:]}')
    key = hashlib.sha256(json.dumps([key, holder[1:], hashlib.sha256(Path(shutil.which(holder[0])).read_bytes()).hexdigest()]).encode()).hexdigest()[:24]
    d = BASE/key; d.mkdir(parents=True, exist_ok=True, mode=0o700)
    t = Ticket(d/f'{time.time_ns()}-{uuid.uuid4().hex[:6]}.json')
    env = {k: v for k, v in os.environ.items() if not k.startswith('GPUQ_')}
    lock = publish(t.path, dict(cmd=a.cmd, cwd=os.getcwd(), env=env, holder=holder, guard=shlex.split(a.guard), max_sec=a.max_sec,
                                attached_sec=a.attached_sec or max(60, a.max_sec-120), purpose=a.purpose, desc=a.desc))
    print(f'gpuq-batch: live log {t.log}', file=sys.stderr, flush=True)
    queue = lambda: sp.Popen([GPUQ, 'run', '--cards', '0,1,2', '--wait', str(a.wait), '--max-sec', str(max(BATCH_SEC, a.max_sec+30)), '--purpose', a.purpose,
                              '--desc', a.desc, '--', sys.executable, '-I', os.path.abspath(__file__), '--lead', str(t.path)],
                             stdin=sp.DEVNULL, preexec_fn=die_with_parent)
    child, tries = queue(), 1
    try:
        while not t.res.exists():
            if t.run.exists():
                if alive(t.run) or t.res.exists():
                    time.sleep(.3); continue
                t.alone.touch(); t.run.unlink(missing_ok=True)     # the batch ended without a result for this test
            if child.poll() is not None and not t.res.exists() and not t.run.exists():
                if not t.led.exists() or tries == 2:               # refused, queue timeout, or failed twice
                    return child.returncode or 1
                t.led.unlink(); t.alone.touch(); child = queue(); tries += 1
            time.sleep(.3)
        r = json.loads(t.res.read_text())
        if t.log.exists():
            sys.stdout.buffer.write(t.log.read_bytes()); sys.stdout.flush()
        print(f"gpuq-batch: {r['how']}, exit {r['rc']}", file=sys.stderr)
        return r['rc']
    finally:
        # A waiting job leaves the queue with its client. A running one is this test's own batch: it goes on for the others.
        if child.poll() is None and not t.led.exists():
            child.terminate()
        for f in (t.path, t.run, t.res, t.alone, t.led, t.log):
            f.unlink(missing_ok=True)
        lock.close()


# --- the side inside the gpuq job ---

class Lead:
    def __init__(self, path):
        self.me, self.dir = Ticket(path).load(), Path(path).parent
        self.end = time.monotonic()+max(BATCH_SEC, self.me.max_sec+30)-END_SEC
        self.holder, self.ready, self.sock = None, threading.Event(), str(self.dir/f'{os.getpid()}.sock')
        self.grant = {k: v for k, v in os.environ.items() if k.startswith('GPUQ_') or k in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'VJ_GPU_DEVICES')}
        self.shown = dict(job=os.environ.get('GPUQ_JOB_ID'), started=time.time(), loaded=None, tests=[])

    def show(self):
        write(BASE/'batch.json', self.shown)

    def left(self):
        return self.end-time.monotonic()

    def waiting(self):
        r = []
        for p in sorted(self.dir.glob('*.json')):
            t = Ticket(p)
            if not alive(p) and time.time()-p.stat().st_mtime > 3600:      # left behind by a killed caller
                for f in (t.path, t.run, t.res, t.alone, t.led, t.log): f.unlink(missing_ok=True)
                continue
            if p != self.me.path and not (t.run.exists() or t.res.exists() or t.alone.exists()) and alive(p):
                try: r.append(t.load())
                except (OSError, ValueError): pass
        return r

    def start_holder(self):
        t0 = time.monotonic()
        self.holder = sp.Popen([*self.me.guard, self.me.holder[0], '--serve', '--sock', self.sock, *self.me.holder[1:]], stdin=sp.DEVNULL, stdout=sp.PIPE,
                               text=True, env=self.me.env | self.grant, cwd=self.me.cwd, start_new_session=True, preexec_fn=die_with_parent)
        def read():
            for line in self.holder.stdout:
                print('holder:', line.rstrip(), flush=True)
                if line.startswith('HOLDER READY'): self.ready.set()
        threading.Thread(target=read, daemon=True).start()
        while not self.ready.is_set() and self.holder.poll() is None and time.monotonic()-t0 < LOAD_SEC and self.left() > 0:
            time.sleep(.1)
        self.shown['loaded'] = time.time() if self.ready.is_set() else None
        return self.ready.is_set() and self.check()

    def ask(self, what):
        t0 = time.monotonic()
        while True:
            try: rc = sp.run([self.me.holder[0], what, '--sock', self.sock], cwd=self.me.cwd, env=self.me.env | self.grant, timeout=60).returncode
            except (OSError, sp.TimeoutExpired): return -1
            if rc != ATTACHED or time.monotonic()-t0 > 4: return rc
            time.sleep(.2)                              # the holder notices the end of a test within about 2 s

    def check(self):
        return self.holder.poll() is None and self.ask('--check') == 0

    def kill(self, p, first=signal.SIGINT):
        for sig, sec in ((first, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
            try: os.killpg(p.pid, sig)
            except ProcessLookupError: pass
            try: p.wait(sec); break
            except sp.TimeoutExpired: pass
        try: os.killpg(p.pid, signal.SIGKILL)        # nothing of a finished test may keep card memory
        except ProcessLookupError: pass

    def stop_holder(self):
        if self.holder:
            if self.holder.poll() is None:
                self.ask('--stop')
                try: self.holder.wait(15)
                except sp.TimeoutExpired: pass
            self.kill(self.holder); self.holder = None
        t0 = time.monotonic()
        while time.monotonic()-t0 < 30:
            if all(int(Path(f).read_text()) < DRAINED for f in glob.glob(VRAM)): return True
            time.sleep(.5)
        print('card memory not empty', flush=True); return False

    def test(self, t, shared):
        """Run one test. True: go on with the batch. Without a valid result the test is marked to run alone."""
        lock = publish(t.run, dict(lead=os.getpid()))
        if not lock: return True
        item = dict(purpose=t.purpose, desc=t.desc, started=time.time(), ended=None, rc=None)
        self.shown['tests'].append(item); self.show()
        env = t.env | self.grant | ({'VJ_HOLDER_SOCK': self.sock} if shared else {})
        limit, t0, why = t.attached_sec if shared else t.max_sec, time.monotonic(), ''
        with open(t.log, 'wb') as log:
            try: p = sp.Popen([*t.guard, *t.cmd], cwd=t.cwd, env=env, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT, start_new_session=True, preexec_fn=die_with_parent)
            except OSError as e:
                log.write(f'gpuq-batch: {e}\n'.encode()); p = None
            while p and p.poll() is None:
                if time.monotonic()-t0 > limit or self.left() <= 0: why = 'time limit'
                elif shared and self.holder.poll() is not None: why = 'holder ended'
                elif not alive(t.path): why = 'caller gone'
                if why: self.kill(p); break
                time.sleep(.1)
            if p: self.kill(p)
        rc = 127 if not p else 124 if why == 'time limit' else p.returncode if p.returncode >= 0 else 128-p.returncode
        text = t.log.read_bytes() if t.log.exists() else b''
        heat, crashed = rc in HEAT or b'STOPPED at' in text, bool(why) or rc >= 128
        good = not shared or (self.check() and (not p or b'HOLDER ATTACHED' in text) and rc not in (MISS, 76) and why != 'holder ended')
        ok = not shared or self.holder.poll() is None and (good or self.check())
        item.update(ended=time.time(), rc=rc if good else None, repeat=not good); self.show()
        print(f'{t.purpose}: rc={rc} valid={good} {why}', flush=True)
        if not good:                                      # its log is replaced by the run alone, so keep the reason here
            for line in [l for l in text.decode(errors='replace').splitlines() if l.startswith(('HOLDER ', 'gpuq-batch:'))][:5]:
                print(f'{t.purpose}: dropped attempt: {line}', flush=True)
        if why != 'caller gone':
            if good or heat and rc != 76:                 # 76: it never started, so it gets its own turn
                n = sum(1 for x in self.shown['tests'] if x['rc'] is not None)
                t.finish(rc, f'test {n} after one load' if shared else 'ran alone')
            else:
                t.alone.touch()
        t.run.unlink(missing_ok=True); lock.close()
        return ok and not crashed and not heat

    def go(self):
        self.me.led.touch()
        if self.me.res.exists(): return                       # served by an earlier batch meanwhile
        self.show()
        try:
            shared = not self.me.alone.exists() and bool(self.waiting()) and self.start_holder()
            if shared:
                on = self.test(self.me, True)
                while on and not self.me.alone.exists():
                    # Only take what surely fits; the others keep their place in the queue.
                    t = next((t for t in self.waiting() if t.attached_sec+5 <= self.left()), None)
                    if not t: break
                    on = self.test(t, True)
            clean = self.stop_holder()
            if not self.me.res.exists() and alive(self.me.path):
                if clean and self.left() >= self.me.max_sec: self.test(self.me, False)
                else: self.me.alone.touch()                   # the caller queues it once more
        finally:
            self.stop_holder(); (BASE/'batch.json').unlink(missing_ok=True)


def main():
    if sys.argv[1:2] == ['--lead']:
        if not os.environ.get('GPUQ_JOB_ID'): sys.exit('gpuq-batch: --lead only runs inside a gpuq job')
        out = open(BASE/'lead.log', 'a'); os.dup2(out.fileno(), 1); os.dup2(out.fileno(), 2)   # the caller may leave first
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        return Lead(sys.argv[2]).go()
    p = argparse.ArgumentParser(prog='gpuq-batch', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--holder', required=True); p.add_argument('--guard', default='')
    p.add_argument('--max-sec', type=int, required=True, help='limit when the test runs alone and loads by itself')
    p.add_argument('--attached-sec', type=int, help='limit when the model is already loaded (default: 120 less, at least 60)')
    p.add_argument('--wait', type=int, default=3600); p.add_argument('--purpose', required=True); p.add_argument('--desc', required=True)
    p.add_argument('cmd', nargs='+')
    a = p.parse_args()
    if os.environ.get('GPUQ_JOB_ID'): p.error('do not nest inside a gpuq job')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143)); signal.signal(signal.SIGHUP, lambda *_: sys.exit(129))
    return submit(a)


if __name__ == '__main__':
    sys.exit(main())
