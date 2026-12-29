# guarded.py CMD...: my copy of w5_dense_trunk_neon/guarded.py plus the junction sensor: start below 56 C memory, stop at 72 C memory or 90 C junction
import glob, os, signal, subprocess, sys, time
D = [glob.glob(f'/sys/bus/pci/devices/0000:{b}:00.0/hwmon/hwmon*')[0] for b in ('0c', '45', '48')]
def sensor(label):
    r = [f[:-5]+'input' for d in D for f in glob.glob(d+'/temp*_label') if open(f).read().strip() == label]
    assert len(r) == len(D), label; return r
F = {k: sensor(k) for k in ('mem', 'junction')}
def temps(k): return [int(open(f).read()) // 1000 for f in F[k]]
STOP, START = {'mem': int(os.getenv('GUARD_MEM', 72)), 'junction': int(os.getenv('GUARD_JUNCTION', 90))}, 56
if not (0 < STOP['mem'] <= 72 and 0 < STOP['junction'] <= 90): sys.exit('REFUSE: guard limits exceed the local safety envelope')
t0 = time.time()
while max(temps('mem')) > START and time.time() - t0 < 120: time.sleep(1)
if max(temps('mem')) > START: print('not cool enough to start', temps('mem'), file=sys.stderr); sys.exit(76)
p = subprocess.Popen(sys.argv[1:], preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
peak = {k: [0] * 3 for k in F}
asked = []   # Ctrl-C or the end of the lease: the engine gets the signal itself; stay and guard until it has ended, pass it on after 3 s if it did not react
signal.signal(signal.SIGINT, lambda *_: asked.append(time.time()))
PEAK = os.getenv('GUARD_PEAKS')
HEAT = os.getenv('HY41_HEAT')      # for the engine, which pauses by itself: the hottest memory and junction. So only this program reads the sensors.
def save():
    if PEAK: open(PEAK, 'w').write(f"{time.time()-t0:.0f} s, peak memory C {peak['mem']} junction C {peak['junction']}\n")
def show(): save(); print('peak memory C', peak['mem'], 'junction C', peak['junction'], file=sys.stderr)
while p.poll() is None:
    try: t = {k: temps(k) for k in F}
    except OSError: time.sleep(.1); continue
    if HEAT: open(HEAT + '.new', 'w').write('%d %d\n' % (max(t['mem']), max(t['junction']))); os.replace(HEAT + '.new', HEAT)
    n = {k: [max(a, b) for a, b in zip(peak[k], t[k])] for k in F}
    if n != peak: peak = n; save()
    if asked and time.time() - asked[0] > 3: asked[0] = float('inf'); p.send_signal(signal.SIGINT)
    hot = [k for k in F if max(t[k]) >= STOP[k]]
    if hot:
        print('STOPPED at', *(f'{k} temperature {t[k]}' for k in hot), file=sys.stderr); p.send_signal(signal.SIGINT)
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.terminate()
        show(); sys.exit(75)
    time.sleep(.2)
show(); sys.exit(p.returncode)
