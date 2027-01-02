import fcntl, os, runpy, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

class Queue(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        env = patch.dict(os.environ, dict(HOME=td.name, GPUQ_ROOT=td.name,
            GPUQ_STATE_DIR=td.name+'/state', GPUQ_SYSFS_ROOT=td.name+'/sys',
            GPUQ_LEASE_FILE=td.name+'/leases/fake.json', GPUQ_EXPECTED_MI50='3', GPUQ_RAS_WATCH='0'), clear=True)
        env.start(); self.addCleanup(env.stop)
        self.q = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('gpuq'))))
        self.q._make_fake_sysfs(td.name+'/sys', n_cards=3)

    def take(self, supervised=True):
        return self.q.acquire('fixture','test',60,1,0,0,False,'fixture',supervised=supervised)

    def seed(self, supervised=True, dead=False):
        self.assertTrue(self.take(supervised)['ok'])
        st=self.q.load_state(); h=st['holders'][0]
        if dead: h['pidStart']='wrong-start'
        else: h['expiresAt']=self.q.now_ms()-1
        self.q.save_state(st); self.q.mirror_sync(st)
        return SimpleNamespace(token=h['token'], cards=1, any=True)

    def test_expired_live(self):
        a=self.seed()
        for _ in range(3):
            self.assertNotEqual(self.q.cmd_verify(a),0)
            self.assertNotEqual(self.q.cmd_token(a),0)
            self.assertNotEqual(self.q.cmd_load(a),0)
            self.assertEqual(self.take().get('reason'),'busy')
            self.assertTrue(Path(self.q.lease_file()).exists())

    def test_supervisor_lost(self):
        a=self.seed(dead=True)
        self.assertNotEqual(self.q.cmd_verify(a),0)
        self.assertEqual(self.take().get('reason'),'busy')

    def test_no_early_release(self):
        self.assertNotEqual(self.q.cmd_release(self.seed()),0)
        self.assertEqual(self.take().get('reason'),'busy')

    def test_child_crosses_deadline(self):
        # A CPU child forces expiry, then acts as the second queue client.
        code = f'''import runpy, os
q = runpy.run_path({str(Path(__file__).resolve().with_name('gpuq'))!r})
with q['StateLock']():
    st=q['load_state']()
    st['holders'][0]['expiresAt']=q['now_ms']()-1
    q['save_state'](st)
r=q['acquire']('other','test',60,1,0,0,False,'test')
assert r.get('reason')=='busy', r.get('reason')
'''
        self.assertEqual(self.q.main(['run','--purpose','cpu-only','--',sys.executable,'-c',code]),0)
        self.assertFalse(self.q.load_state()['holders'])
        self.assertTrue(self.take()['ok'])

    def test_manual_expiry(self):
        self.seed(False)
        self.assertTrue(self.take()['ok'])

    def test_late_lock_loss(self):
        with patch.dict(self.q.cmd_run.__globals__, _take_legacy_lock=lambda: None):
            self.assertNotEqual(self.run_fixture(),0)
        self.assertFalse((self.root/'started').exists())
        self.assertFalse(self.q.load_state()['holders'])

    def test_legacy_conflict(self):
        path=self.root/'run/gpu.lock'; path.parent.mkdir(exist_ok=True)
        with path.open('w') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            self.assertNotEqual(self.run_fixture(),0)
            self.assertFalse((self.root/'started').exists())
        self.assertEqual(self.run_fixture(),0)
        self.assertTrue((self.root/'started').exists())
        self.assertFalse(self.q.load_state()['holders'])

    def run_fixture(self):
        return self.q.main(['run','--purpose','cpu-only','--',sys.executable,'-c',
            f'from pathlib import Path; Path({str(self.root / "started")!r}).touch()'])

if __name__=='__main__': unittest.main()
