import os, subprocess, sys, time, unittest
from pathlib import Path
import test_queue

class Sessions(unittest.TestCase):
    setUp = test_queue.Queue.setUp
    def test_clients(self):
        binary=os.environ.get('IGNORED') or str(Path(__file__).with_name('gpuq').resolve())
        rig='/srv/dev/projects/vegajet-universal/tools/rig_queue.sh'
        env=dict(os.environ,PATH='/usr/local/bin:/usr/bin:/bin',GPUQ_POLL_SEC='.04',RIG_LOCK_DIR=str(self.root/'locks'),RIG_RESULTS=str(self.root/'results'))
        def start(name, card, code):
            args=[binary,'run','--purpose','cpu-only','--cards',card,'--','bash',rig,'--cards',card,'--timeout','10','--',sys.executable,'-c',code]
            proc=subprocess.Popen(args,env=dict(env,HERMES_SESSION_ID=name),cwd=self.root,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            self.addCleanup(proc.wait,12)
            return proc
        def until(predicate):
            deadline=time.monotonic()+5
            while not predicate():
                self.assertLess(time.monotonic(),deadline); time.sleep(.025)
        first=start('first','0',"import time,pathlib; p=pathlib.Path; p('ready').touch();\nwhile not p('done').exists(): time.sleep(.025)")
        self.addCleanup((self.root/'done').touch)
        until(lambda:(self.root/'ready').exists())
        second=start('second','0',"import pathlib; pathlib.Path('ran').touch()")
        until(lambda:any(q['session']=='second' for q in self.q.load_state()['queue']))
        third=start('third','1',"import os; assert os.environ['VJ_GPU_DEVICES']=='1'")
        self.assertEqual(third.wait(5),0); self.assertIsNone(second.poll())
        cancelled=start('cancelled','0',"import pathlib; pathlib.Path('wrong').touch()")
        until(lambda:any(q['session']=='cancelled' for q in self.q.load_state()['queue']))
        subprocess.run([binary,'cancel','--session','cancelled'],env=env,check=True,timeout=3)
        self.assertEqual(cancelled.wait(3),5)
        (self.root/'done').touch()
        self.assertEqual(first.wait(5),0); self.assertEqual(second.wait(5),0)
        self.assertTrue((self.root/'ran').exists()); self.assertFalse((self.root/'wrong').exists())
        st=self.q.load_state(); self.assertFalse(st['queue'] or st['holders'])
