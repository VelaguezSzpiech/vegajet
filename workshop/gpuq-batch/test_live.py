"""Batch runner through a real broker with a stand-in holder and test. BATCHQ_GPUQ picks the client: use the CPU fixture,
so that no card time is spent."""
import json, os, subprocess as sp, sys, tempfile, time
from pathlib import Path
G = os.environ['BATCHQ_GPUQ']      # no default: never the live queue by accident
src = (Path(__file__).parent/'test_batch.py').read_text()
fake = {}; exec(src[src.index('FAKE = '):src.index('class Batch')], fake)
d = Path(tempfile.mkdtemp(prefix='gpuq-batch-live-')); (d/'vram').write_text('0')
for n in ('holder', 'test'): (d/n).write_text(fake['FAKE'][n]); (d/n).chmod(0o755)
env = os.environ | dict(FAKE=str(d), BATCHQ_DIR=str(d/'b'), BATCHQ_SEC='90', BATCHQ_VRAM=str(d/'vram'))
def add(w): return sp.Popen([sys.executable, Path(__file__).parent/'gpuq_batch.py', '--holder', f'{d}/holder --model m', '--max-sec', '30', '--attached-sec', '15', '--purpose', 'batch-live-'+w,
    '--desc', 'Checks the batch runner through the real queue; takes a few seconds and loads nothing', '--', str(d/'test'), w], env=env, stdout=sp.PIPE, stderr=sp.PIPE, text=True)
def queued():
    for _ in range(60):          # the service may be restarting
        p = sp.run([G, 'status'], capture_output=True, text=True)
        if p.returncode == 0: return [j['purpose'] for j in json.loads(p.stdout)['jobs'] if j['purpose'].startswith('batch-live-')]
        time.sleep(1)
    sys.exit('no queue status')
blocker = sp.Popen([G, 'run', '--cards', '0,1,2', '--wait', '3600', '--max-sec', '20', '--purpose', 'batch-live-hold', '--desc', 'Keeps the cards for five seconds so that the batch check can line up', '--', 'sleep', '5'], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
while 'batch-live-hold' not in queued(): time.sleep(1)
ps = {w: add(w) for w in ('a', 'fail', 'gone', 'c')}
t0 = time.time()
while len(queued()) < 5 and time.time()-t0 < 5: time.sleep(.2)
print('queued:', queued()); ps['gone'].terminate(); ps['gone'].wait(); time.sleep(1); left = queued(); print('after one caller left:', left)
r = {}
for w in ('a', 'fail', 'c'): o, e = ps[w].communicate(timeout=3700); r[w] = (ps[w].returncode, 'shared' in o, e.strip().splitlines()[-1])
time.sleep(4); loads = (d/'loads').read_text().split() if (d/'loads').exists() else []; files = [x.name for x in (d/'b').rglob('*') if x.is_file() and x.name != 'lead.log']
print(r, 'loads', loads, 'left in queue', queued(), 'files', files)
ok = 'batch-live-gone' not in left and [r[w][:2] for w in r] == [(0, True), (3, True), (0, True)] and loads == ['l'] and not queued() and not files
print((d/'b'/'lead.log').read_text() if (d/'b'/'lead.log').exists() else 'the runner never started'); print('PASS' if ok else 'FAIL'); sys.exit(not ok)
