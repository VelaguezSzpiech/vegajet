import contextlib, io, tempfile, unittest, hyper
from pathlib import Path
A = dict(hyper.DEFAULT)
class T(unittest.TestCase):
    def test_decide(self):
        d = hyper.decide
        self.assertFalse(d(A, False, 0, 2, 1000))
        self.assertTrue(d(A, False, 0, 3, 1000))
        self.assertTrue(d(A, True, 0, 1, 1000))
        self.assertFalse(d(A, True, 0, 0, 1000))
        self.assertTrue(d(A, True, 950, 0, 1000))
        self.assertTrue(d(A, True, 0, None, 1000))
        self.assertFalse(d(A, False, 0, None, 1000))
        self.assertFalse(d({**A, 'mode': 'off'}, True, 999, 50, 1000))
        self.assertTrue(d({**A, 'mode': 'on'}, False, 0, 0, 1000))
    def run_apply(self, want, active, manual):
        calls = []
        def call(name, **k):
            if name == 'get_status': return {'controls': [{'id': f, 'manual': manual} for f in hyper.FANS]}
            calls.append(k['manual'])
        hyper.apply(want, active, call); return calls
    def test_apply(self):
        self.assertEqual(self.run_apply(True, False, None), [100]*len(hyper.FANS))
        self.assertEqual(self.run_apply(True, True, 100), [])
        self.assertEqual(self.run_apply(True, False, 60), [])      # user's own value
        self.assertEqual(self.run_apply(False, True, 100), [None]*len(hyper.FANS))
        self.assertEqual(self.run_apply(False, True, 60), [])
        self.assertEqual(self.run_apply(False, False, 100), [])
    def test_one_refused_fan(self):
        done, one = [], dict(hyper.FANS); self.addCleanup(lambda: (hyper.FANS.clear(), hyper.FANS.update(one))); hyper.FANS['second'] = 'second'
        def call(name, **k):
            if name == 'get_status': return {'controls': [{'id': f, 'manual': 100} for f in hyper.FANS]}
            if k['control'] == list(hyper.FANS)[0]: raise RuntimeError('refused')
            done.append(k['control'])
        with self.assertRaises(RuntimeError): hyper.apply(False, True, call)
        self.assertEqual(done, list(hyper.FANS)[1:])
    def test_agent(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            hyper.CONF = Path(t)/'c.json'; why = ['--reason', 'Measures the noise of a card']
            for bad in (['off'], ['off', '--reason', 'x'], ['off', *why, '--minutes', '0'], ['off', *why, '--minutes', '481'], ['set', '9', '1']):
                with self.assertRaises(SystemExit): hyper.agent(bad, 1000)
            off = hyper.agent(['off', *why, '--minutes', '10'], 1000); hyper.store(hyper.CONF, off)
            self.assertEqual((off['mode'], off['until']), ('off', 1600))
            self.assertFalse(hyper.decide(hyper.current(off, 1599), True, 0, 50, 1599))
            self.assertTrue(hyper.decide(hyper.current(off, 1600), False, 0, 50, 1600))        # back to auto by itself
            self.assertEqual(hyper.agent(['auto'], 1100)['mode'], 'auto')
            self.assertIsNone(hyper.agent([], 1100)); self.assertIsNone(hyper.agent(['status'], 1100))
            hyper.store(hyper.CONF, {**A, 'mode': 'off'})                                       # the owner's setting stays
            for x in (['auto'], ['on', *why]):
                with self.assertRaises(SystemExit): hyper.agent(x, 1100)
unittest.main()
