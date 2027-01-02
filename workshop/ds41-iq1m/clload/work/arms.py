#!/usr/bin/env python3
"""arms.py IQ MOD GGUF PLACE INPUT POS ARM...   ARM = THREADS[:drop]
Whole engine runs one after the other inside one card job. Signals of the heat guard and the queue go to the running engine."""
import glob, os, signal, subprocess, sys, time
iq, mod, gguf, place, inp, pos, *arms = sys.argv[1:]
child, stop = None, False
def forward(n, _):
    global stop
    stop = True
    if child and child.poll() is None: child.send_signal(n)
for n in (signal.SIGINT, signal.SIGTERM): signal.signal(n, forward)
def fresh():
    signal.signal(signal.SIGINT, signal.default_int_handler); signal.signal(signal.SIGTERM, signal.SIG_DFL)
def free(): return next(int(x.split()[1]) // 1024 for x in open('/proc/meminfo') if x.startswith('MemFree'))
rc = 0
for a in arms:
    threads, _, drop = a.partition(':')
    if drop:
        for f in glob.glob(os.path.join(os.path.dirname(gguf), '*.gguf')):
            d = os.open(f, os.O_RDONLY); os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED); os.close(d)
    if stop: rc = 130; break
    print(f"ARM {a} start {time.strftime('%T')} load {os.getloadavg()[0]:.0f} free_MB {free()}", flush=True)
    t = time.time()
    child = subprocess.Popen([iq, '--no-fallback', '--verify-sweep', gguf, place, mod, inp, pos],
                             env=dict(os.environ, VJ_IQ_LOAD_THREADS=threads), preexec_fn=fresh)
    rc = child.wait()
    print(f"ARM {a} end rc={rc} wall_s={time.time() - t:.1f}", flush=True)
    if rc: break
sys.exit(rc if rc >= 0 else 128 - rc)
