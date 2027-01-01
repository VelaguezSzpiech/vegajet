import json, sys, tempfile, unittest
from pathlib import Path
from engine import kernel_model as k, lessons as l
sys.path.insert(0, str(l.GATE))
import order_check, run_check

def dump(*rows): return '\n'.join('\t'.join(r) for r in rows)

class Order(unittest.TestCase):
    W, X = ('q0', 'write', '1', '-', 's1', '-', '0:100-200'), ('q1', 'read', '0', '-', '-', '0:180-190', '-')
    def test_race_and_signal(self):
        self.assertIn('without an order', order_check.races(dump(self.W, self.X))[0])
        self.assertEqual(order_check.races(dump(self.W, ('q1', 'read', '0', 's1', '-', '0:180-190', '-'))), [])
    def test_order_through_a_waiting_packet(self):
        self.assertEqual(order_check.races(dump(self.W, ('q1', 'and', '1', 's1', '-', '-', '-'), self.X)), [])
    def test_other_card_is_no_conflict(self):
        self.assertEqual(order_check.races(dump(self.W, ('q1', 'read', '0', '-', '-', '1:180-190', '-'))), [])
    def test_same_queue_needs_the_barrier(self):
        a, b = ('q0', 'a', '0', '-', '-', '-', '0:0-8'), ('q0', 'b', '0', '-', '-', '0:0-8', '-')
        q = ('q1', 'z', '0', '-', '-', '1:0-8', '-')
        self.assertEqual(len(order_check.races(dump(a, b, q))), 1)
        self.assertEqual(order_check.races(dump(a, b[:2]+('1',)+b[3:], q)), [])
    def test_unknown_signal_cycle_and_bad_dump(self):
        self.assertIn('nobody sets', order_check.races(dump(self.W, self.X[:3]+('s9',)+self.X[4:]))[0])
        c = dump(('q0', 'a', '0', 's2', 's1', '-', '0:0-8'), ('q1', 'b', '0', 's1', 's2', '0:0-8', '-'))
        self.assertIn('circular', order_check.races(c)[-1])
        self.assertTrue(order_check.races('x')); self.assertTrue(order_check.races(''))

class Lessons(unittest.TestCase):
    def proof(self, op='dense_new', claim='x', **kw):
        part = dict(op=op, layers=40, delta_us=8.0, block='dense_q5k_row1', **kw)
        return dict(claim=claim, impact=dict(rows=1, parts=[part], step_us_saved=320.0), active='ARM new=1')
    def test_mechanism_and_wording(self):
        self.assertTrue(any('mechanism' in x for x in l.check(self.proof())))
        e = l.check(self.proof(claim='fuse both launches', mechanism='other'))
        self.assertTrue(any('fuse' in x for x in e))
    def test_change_is_required_and_limits(self):
        p = self.proof(mechanism='fuse_independent')
        self.assertTrue(any('"change"' in x for x in l.check(p)))
        p['impact']['parts'][0]['change'] = {'launches': 1}
        self.assertAlmostEqual(l.credit(p)[0], 40*k.load()['dense'][0], delta=1)
    def test_fewer_instructions_earn_nothing_without_a_measurement(self):
        self.assertEqual(l.credit(self.proof(mechanism='instruction_cut'))[0], 0)
    def test_all_engines_outcomes(self):
        from engine import outcomes as o
        d = o.load(); self.assertGreater(len(d), 100)
        self.assertEqual({x['kind'] for x in d}-set(o.KINDS), set()); self.assertTrue(all(x['before'] > 0 < x['after'] for x in d))
        self.assertEqual(o.verdict('parallelize', d), 'yes'); self.assertEqual(o.weight('split', d)[0], 0)
        full, half = (l.credit(self.proof(mechanism=m))[0] for m in ('parallelize', 'share_read'))
        self.assertGreater(full, 0); self.assertLessEqual(full, 320); self.assertGreaterEqual(full, half); self.assertEqual(l.credit(self.proof(mechanism='split'))[0], 0)
    def test_general_law_and_cap(self):
        from engine import general as g
        w = dict(launches=1, bytes=8650752, weights=12582912, format='Q5_K', rows=1)
        us, known = g.law(w); self.assertTrue(known); self.assertAlmostEqual(us, 17.6, delta=2)
        self.assertFalse(g.law(dict(w, format='MXFP4'))[1]); self.assertLess(g.law(dict(w, rows=6, arith='int8'))[0], g.law(dict(w, rows=6))[0]); self.assertEqual(g.reachable(us-1, w), 0)
        for bad in (None, {}, dict(w, speed=1), dict(w, bytes=-1), dict(w, bytes=True)):
            with self.assertRaises((ValueError, TypeError)): g.law(bad)
        p = self.proof(mechanism='parallelize', now_us=us+1, after=w); self.assertAlmostEqual(l.credit(p)[0], 40, delta=1)
        self.assertGreater(g.judge('parallelize', 100, w)[0], g.judge('share_read', 100, w)[0]); self.assertEqual(g.judge('split', 100, w)[0], 0)
        with self.assertRaises(ValueError): g.judge('less_work', 100, w)
        self.assertAlmostEqual(g.judge('fewer_launches', 100, w, dict(w, launches=3))[0], 2*k.load()['dense'][0], delta=.01)
        self.assertTrue(any('now_us' in x for x in l.check(self.proof(mechanism='parallelize'))))
    def test_current_base_replaces_the_old_one(self):
        self.assertLess(l.ratio('second_queue', l.load())[0], .1)
        self.assertAlmostEqual(l.ratio('second_queue', l.load(), 'prompt')[0], .52, places=2)   # side1: the prompt has its own case
    def test_wrong_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d); (r/'a').write_text('clang -O3 -ffp-contract=off'); (r/'b').write_text('clang -O3')
            (r/'v').write_text('PASS schedule exact'); p = self.proof(mechanism='instruction_cut')
            p.update(same_values='v', build=dict(new='a', old='b')); e = ' '.join(l.check(p, r))
            self.assertIn('same_values', e); self.assertIn('ffp-contract differs', e)
            (r/'v').write_text('PASS blk.7 real=1 bitEq=1'); p['build']['new'] = 'b'; e = ' '.join(l.check(p, r))
            self.assertNotIn('same_values', e); self.assertNotIn('ffp-contract', e)
    def test_probe_must_be_a_good_card_run(self):
        self.assertTrue(l.probe_error({'log': 'x/work/notes.log', 'delta_us': 3}))
    def test_run_check(self):
        self.assertTrue(run_check.verdict('aux queue CREATE_QUEUE failed gpu=0', [('s', None)]))
        self.assertTrue(run_check.verdict('MEASURED ARM', [('s', 'AUX active')]))
        self.assertFalse(run_check.verdict('AUX active q=3', [('s', 'AUX active')]))
    def test_kernel_model(self):
        for bad in ({}, {'launches': -1}, {'speed': 3}):
            with self.assertRaises(ValueError): k.saving_us(bad)
        with self.assertRaises(ValueError): k.kernel_us(dict(format='Q3_K', weights=1, bytes=1))
        us, _ = k.kernel_us(dict(format='Q5_K', weights=12582912, bytes=8650752, rows=1))
        self.assertAlmostEqual(us, 17.616, delta=2.6)
    def test_rows_per_expert(self):
        from engine import general
        w = dict(launches=1, bytes=1, weights=2013265920, rows=16)
        self.assertAlmostEqual(general.law(dict(w, format='Q1_0'))[0], 7000, delta=1100)
        self.assertLess(general.law(dict(w, format='IQ1_S'))[0], 8706)
    def test_simulated_kernels(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            def put(n, us, **k):
                with open(f'{d}/{n}', 'w') as f:
                    json.dump(dict(dict(tool='irongate-sim', model='v', parameters={}, rc=0, stopped=False, failed={}, kernels={'k@8': dict(runs=3, us=us)}), **k), f)
                return dict(log=n, kernels={'k@8': 2})
            q = dict(op='x', now_us=200., simulated=dict(base=put('a', 95.), new=put('b', 76.)))
            self.assertAlmostEqual(l.simulated(q, d)[0], 34.0, places=3)
            for bad in (dict(rc=1), dict(failed={'x': 1}), dict(model='w'), dict(parameters={'dram': 9}), dict(stopped=True)):
                self.assertEqual(l.simulated(dict(q, simulated=dict(base=put('a', 95.), new=put('c', 10., **bad))), d)[0], 0)
            self.assertEqual(l.simulated(dict(q, now_us=400.), d)[0], 0)
            self.assertEqual(l.simulated(dict(q, simulated=dict(base=put('a', 95.), new=put('e', 94.))), d)[0], 0)

    def test_ceiling_needs_the_measured_lines(self):
        c = dict(log='clprefill/work/cards/gucold1.log', base_us=8041.6, without_us=6695.9)
        self.assertAlmostEqual(l.ceiling(dict(now_us=100., ceiling=c)), 16.73, places=1)
        self.assertEqual(l.ceiling(dict(now_us=100., ceiling=dict(c, without_us=6000.0))), 0)
        self.assertEqual(l.ceiling(dict(now_us=100., ceiling=dict(c, log='clprefill/work/x.log'))), 0)
        self.assertEqual(l.ceiling(dict(now_us=100.)), 0)

if __name__ == '__main__': unittest.main()
