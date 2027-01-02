import os, io, unittest, time
from types import SimpleNamespace
from unittest.mock import patch
import test_queue

class Coordination(unittest.TestCase):
    def test_legacy_retries(self):
        import fcntl
        path=self.root/'run/gpu.lock'; path.parent.mkdir(exist_ok=True)
        with path.open('w') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            with patch.object(time,'sleep',lambda delay: fcntl.flock(f,fcntl.LOCK_UN)):
                self.assertTrue(self.request(2)['ok'])
    def test_lost_owner_actionable(self):
        self.request(0); st=self.q.load_state(); st['holders'][0]['pidStart']='gone'; self.q.save_state(st)
        result=self.request(.05)
        self.assertIn('verified recovery',result.get('detail',''))
        self.assertEqual(len(self.q.load_state()['holders']),1)
    setUp = test_queue.Queue.setUp
    def request(self, wait=-1, cards=(0,), supervised=True):
        return self.q.acquire('worker','cpu fixture',60,1,0,wait,False,'test',cards=list(cards),supervised=supervised,log=io.StringIO())
    def drain(self, delay):
        st=self.q.load_state()
        st['holders']=[]
        self.q.save_state(st); self.q.mirror_sync(st)
    def test_default_wait(self):
        self.assertTrue(self.request(0)['ok'])
        with patch.object(time,'sleep',self.drain):
            self.assertTrue(self.request()['ok'])
    def test_manual_wait(self):
        self.assertTrue(self.request(0)['ok'])
        def wake(delay):
            st=self.q.load_state(); self.q.reap(st)
            self.assertEqual(len(st['queue']),1)
            self.drain(delay)
        with patch.object(time,'sleep',wake):
            self.assertTrue(self.request(2,supervised=False)['ok'])
    def test_cancel_before_grant(self):
        self.assertTrue(self.request(0)['ok'])
        def cancel(delay):
            self.q.cmd_cancel(SimpleNamespace(session='worker',token=None)); self.drain(delay)
        with patch.object(time,'sleep',cancel):
            self.assertEqual(self.request(2).get('reason'),'cancelled')
        self.assertFalse(self.q.load_state()['holders'])
    def test_nested(self):
        outer=self.request(0)
        with patch.dict(os.environ,GPUQ_TOKEN=outer['token']):
            self.assertEqual(self.request(0).get('reason'),'nested')
    def test_deadline(self):
        self.assertTrue(self.request(0)['ok'])
        def wake(delay):
            self.drain(delay); original(.03)
        original=time.sleep
        with patch.object(time,'sleep',wake):
            self.assertEqual(self.request(.02).get('reason'),'wait-timeout')
    def test_await_busy(self):
        self.assertTrue(self.request(0)['ok'])
        a=SimpleNamespace(card_ids='0',cards=1,timeout=.01,vram_below_mb=256,port=None,interval=.02)
        self.assertEqual(self.q.cmd_await_free(a),1)
        a.card_ids='1'; self.assertEqual(self.q.cmd_await_free(a),0)
    def test_disjoint(self):
        self.assertTrue(self.request(0)['ok']); self.assertTrue(self.request(0,(1,))['ok'])
        self.assertEqual(self.request(0).get('reason'),'busy')
    def test_external_drain(self):
        with patch.dict(self.q.acquire.__globals__,_device_busy=unittest.mock.Mock(side_effect=['external client',''])), patch.object(time,'sleep') as sleep:
            self.assertTrue(self.request()['ok']); sleep.assert_called_once()
