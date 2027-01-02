"""The whole path with a stand-in queue, holder and test program. No cards."""
import json, os, stat, subprocess as sp, sys, tempfile, time, unittest
from pathlib import Path
HERE = Path(__file__).parent
FAKE = {'gpuq': '''#!/usr/bin/env python3
import fcntl,os,subprocess,sys,time
d=os.environ['FAKE']; c=sys.argv[sys.argv.index('--')+1:]
n=os.path.join(d,'q',str(time.time_ns())); open(n,'w').close()
import signal; signal.signal(signal.SIGTERM,lambda *_:(os.unlink(n),os._exit(1)))
while os.path.exists(d+'/closed') or sorted(os.listdir(d+'/q'))[0]!=os.path.basename(n): time.sleep(.02)
f=open(d+'/cards','w'); fcntl.flock(f,fcntl.LOCK_EX)
signal.signal(signal.SIGTERM,signal.SIG_IGN)
open(d+'/grants','a').write('g\\n')
r=subprocess.call(c,env=os.environ|{'GPUQ_JOB_ID':'j','GPUQ_CARDS':'0,1,2'})
os.unlink(n); sys.exit(r)
''', 'holder': '''#!/usr/bin/env python3
import os,sys,time,signal
d=os.environ['FAKE']; a=sys.argv
if '--key' in a: print('KEY',a[a.index('--model')+1]); sys.exit()
s=a[a.index('--sock')+1]
if '--check' in a and not os.path.exists(d+'/asked'+s[-8:]): open(d+'/asked'+s[-8:],'w'); sys.exit(4)
if '--check' in a: sys.exit(0 if os.path.exists(s) and open(s).read()=='good' else 3)
if '--stop' in a: os.unlink(s); sys.exit()
open(d+'/loads','a').write('l\\n')
if os.path.exists(d+'/noload'): sys.exit(4)
time.sleep(.3); open(s,'w').write('good'); open(d+'/vram','w').write(str(30<<30)); print('HOLDER READY key=x load_s=1',flush=True)
signal.signal(signal.SIGINT,lambda *_:os.unlink(s))
while os.path.exists(s): time.sleep(.02)
open(d+'/vram','w').write('0')
''', 'test': '''#!/usr/bin/env python3
import os,sys,time
d=os.environ['FAKE']; w=sys.argv[1]; s=os.environ.get('VJ_HOLDER_SOCK'); assert os.environ['GPUQ_CARDS']=='0,1,2'
if not s:
    assert int(open(d+'/vram').read())==0,'loaded beside the holder'
    open(d+'/loads','a').write('t\\n'); print('MEASURED',w,'alone'); sys.exit(3 if w=='fail' else 0)
if w=='miss': print('HOLDER MISS other layout'); sys.exit(79)
if w=='old': print('MEASURED old'); sys.exit(0)
print('HOLDER ATTACHED key=x attach_s=0.1'); print('MEASURED',w,'shared',flush=True)
if w=='late': print('HOLDER MISS import refused'); sys.exit(79)
if w=='hot': print('STOPPED at mem'); sys.exit(75)
if w=='warm': print('not cool enough'); sys.exit(76)
if w=='damage': open(s,'w').write('bad')
if w=='crash': os.abort()
if w=='killholder': os.unlink(s); time.sleep(5)
if w=='slow': time.sleep(60)
if w=='long': time.sleep(1.5)
sys.exit(3 if w=='fail' else 0)
'''}

class Batch(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.d = Path(t.name); (self.d/'q').mkdir(); (self.d/'vram').write_text('0')
        for n, s in FAKE.items(): (self.d/n).write_text(s); (self.d/n).chmod(0o755)
        self.env = os.environ | dict(FAKE=t.name, BATCHQ_DIR=t.name+'/b', BATCHQ_GPUQ=t.name+'/gpuq', BATCHQ_VRAM=t.name+'/vram')
        (self.d/'closed').touch()
    def add(self, what, model='m', sec=40, att=20):
        p = sp.Popen([sys.executable, HERE/'gpuq_batch.py', '--holder', f'{self.d}/holder --model {model}', '--max-sec', str(sec), '--attached-sec', str(att), '--purpose', 'lane-'+what,
                      '--desc', 'x', '--', str(self.d/'test'), what], env=self.env, stdout=sp.PIPE, stderr=sp.PIPE, text=True)
        n = len(list((self.d/'q').iterdir())); t0 = time.time()
        while len(list((self.d/'q').iterdir())) == n and time.time()-t0 < 10: time.sleep(.02)
        return p
    def run_all(self, *ps):
        (self.d/'closed').unlink(missing_ok=True)
        r = []
        for p in ps: o, e = p.communicate(timeout=60); r.append((p.returncode, o.count('shared'), o.count('alone'), e.strip().splitlines()[-1]))
        time.sleep(.3)
        self.assertFalse([x for x in (self.d/'b').rglob('*') if x.is_file() and x.name != 'lead.log'], 'leftovers')
        self.assertFalse(list((self.d/'q').iterdir()))
        (self.d/'closed').touch()
        return [x[:3] for x in r]
    def count(self, n): return (self.d/n).read_text().split() if (self.d/n).exists() else []
    def test_one_load(self):
        self.assertEqual(self.run_all(*[self.add(w) for w in ('a', 'fail', 'c')]), [(0,1,0),(3,1,0),(0,1,0)])
        self.assertEqual(self.count('loads'), ['l'])
    def test_single_and_other_model(self):
        self.assertEqual(self.run_all(self.add('a'), self.add('b', 'other')), [(0,0,1),(0,0,1)])
        self.assertEqual(self.count('loads'), ['t', 't'])
    def test_damage_repeats_only_that_test(self):
        self.assertEqual(self.run_all(self.add('a'), self.add('damage'), self.add('c')), [(0,1,0),(0,0,1),(0,0,1)])
    def test_own_damage(self):
        self.assertEqual(self.run_all(self.add('damage'), self.add('b')), [(0,0,1),(0,0,1)])
    def test_crash_is_a_result(self):
        self.assertEqual(self.run_all(self.add('a'), self.add('crash'), self.add('c')), [(0,1,0),(134,1,0),(0,0,1)])
    def test_miss_and_old_program(self):
        self.assertEqual(self.run_all(self.add('a'), self.add('miss'), self.add('old'), self.add('d')), [(0,1,0),(0,0,1),(0,0,1),(0,1,0)])
        self.assertEqual(self.run_all(self.add('miss'), self.add('b')), [(0,0,1),(0,0,1)])
    def test_late_miss(self):
        self.assertEqual(self.run_all(self.add('a'), self.add('late'), self.add('c')), [(0,1,0),(0,0,1),(0,1,0)])
    def test_heat_ends_batch(self):
        self.assertEqual(self.run_all(self.add('a'), self.add('hot'), self.add('c')), [(0,1,0),(75,1,0),(0,0,1)])
        self.assertEqual(self.run_all(self.add('a'), self.add('warm'), self.add('c')), [(0,1,0),(0,0,1),(0,0,1)])
    def test_holder_dies(self):
        self.assertEqual(self.run_all(self.add('killholder'), self.add('b')), [(0,0,1),(0,0,1)])
    def test_holder_never_loads(self):
        (self.d/'noload').touch(); self.assertEqual(self.run_all(self.add('a'), self.add('b')), [(0,0,1),(0,0,1)])
    def test_time_limit(self):
        self.assertEqual(self.run_all(self.add('slow', att=2), self.add('b')), [(124,1,0),(0,0,1)])
    def test_batch_limit(self):
        self.env['BATCHQ_SEC'] = '55'                      # 30 s of use: the second test's 40 s do not fit
        self.assertEqual(self.run_all(self.add('a', sec=5), self.add('b', sec=5, att=40)), [(0,1,0),(0,0,1)])
    def test_callers_leave(self):
        a, b, c = self.add('long'), self.add('b'), self.add('c'); b.terminate(); b.wait(); time.sleep(.2)
        (self.d/'closed').unlink(); t0 = time.time()
        while not self.count('loads') and time.time()-t0 < 10: time.sleep(.02)
        a.kill(); a.wait()                                     # the owner of the batch goes, the other test still gets its result
        o, e = c.communicate(timeout=60); self.assertEqual((c.returncode, 'MEASURED c' in o), (0, True), e)
        for p in (a, b): p.communicate()
unittest.main()
