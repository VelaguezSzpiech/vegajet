import unittest

from engine import step_model as s


class StepModel(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(s.kind_of('gate_up', 14, 23), 'kernel_few_layers')
        self.assertEqual(s.kind_of('dense_q5k_row1', 40, 6), 'kernel_small')
        self.assertEqual(s.kind_of('aql_prebuilt_replay', 40, 6), 'chain')
        self.assertEqual(s.kind_of('down', 26, 40), 'kernel')

    def test_small_kernel_gets_no_credit_and_can_be_slower(self):
        r = s.predict([dict(op='dense_x', layers=40, delta_us=8, basis='probe')])
        self.assertEqual(r['expected_us'], 0)
        self.assertLess(r['low_us'], 0)

    def test_unmeasured_forecast_is_never_scaled_above_its_probe_factor(self):
        h = s.load()
        for k, v in s.factors(h['whole_step'], h['probe']).items():
            self.assertLessEqual(v['forecast'][0], v['probe'][0]+1e-9, k)

    def test_range_orders_and_launches_add(self):
        a = s.predict([dict(op='x_chain', layers=40, delta_us=10)])
        b = s.predict([dict(op='x_chain', layers=40, delta_us=10, launches=100)])
        self.assertLessEqual(a['low_us'], a['expected_us'])
        self.assertLessEqual(a['expected_us'], a['high_us'])
        self.assertAlmostEqual(b['expected_us']-a['expected_us'], 100*s.LAUNCH_US)

    def test_bad_kind(self):
        with self.assertRaises(ValueError):
            s.predict([dict(op='x', layers=40, delta_us=20, kind='magic')])

    def test_history_is_complete(self):
        h = s.load()
        for e in h['whole_step']:
            self.assertIn(e['kind'], s.KINDS)
            self.assertTrue(e['source'] and s.claimed(e) > 0, e['id'])
        self.assertIn('held_out', s.backtest(h))
        self.assertIn('leave_one_out', s.report(h))
