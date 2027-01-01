import unittest

from engine import step_model as s


class StepModel(unittest.TestCase):
    def test_observed_bundle_replaces_inferred_split_in_training_only(self):
        split = dict(kind='chain', id='split', whole_us=100, forecast_us=200, probe_us=None)
        bundle = dict(split, id='bundle', whole_us=180, supersedes=['split'])
        self.assertEqual(s.factors([split], [])['chain']['forecast'][0], .5)
        self.assertEqual(s.factors([split, bundle], [])['chain']['forecast'][0], .9)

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

    def test_observed_op_never_raises_generic_credit(self):
        part = dict(op='prebuilt_kavram', layers=40, delta_us=15)
        entry = dict(kind='chain', op=part['op'], forecast_us=600, whole_us=347.1, probe_us=None)
        h = dict(whole_step=[entry], probe=[])
        self.assertAlmostEqual(s.predict([part], h)['expected_us'], 347.1)
        entry['whole_us'] = 900
        self.assertEqual(s.predict([part], h)['expected_us'], 600)
        entry.update(whole_us=100, not_fitted='failed gate')
        self.assertEqual(s.predict([part], h)['expected_us'], 600)

    def test_refuted_probes_receive_no_credit(self):
        for op in ('csa_true_overlap', 'csa_m6_t6'):
            part = dict(op=op, layers=40, delta_us=20, launches=40, basis='probe')
            self.assertEqual(s.predict([part])['expected_us'], 0)
        part = dict(op='dense', layers=40, delta_us=10.67)
        for slug in ('dense-q5-waveplanes', 'dense-m6-bfp24'):
            self.assertEqual(s.predict([part], slug=slug)['expected_us'], 0)
        self.assertGreater(s.predict([part], slug='other-dense')['expected_us'], 0)

    def test_bad_kind(self):
        with self.assertRaises(ValueError):
            s.predict([dict(op='x', layers=40, delta_us=20, kind='magic')])

    def test_placement_and_kernel_do_not_move_each_other(self):
        h = s.load()
        place = dict(kind='placement', id='p', op='other_expert_slots', whole_us=100, forecast_us=1000, probe_us=None)
        kernel = dict(place, kind='kernel', id='k', op='other_kernel')
        rest = [e for e in h['whole_step'] if e['kind'] != 'placement']
        was, full = s.factors(rest, h['probe']), s.factors(h['whole_step'], h['probe'])
        for k in s.KINDS:
            if k != 'placement':
                self.assertEqual(was[k], full[k], k)
                self.assertEqual(was[k], s.factors(rest+[place]*3, h['probe'])[k], k)
        more = s.factors(h['whole_step']+[kernel]*3, h['probe'])
        self.assertEqual(more['placement'], full['placement'])
        self.assertNotEqual(more['kernel'], full['kernel'])
        self.assertEqual(s.kind_of('ram_expert_slots_chat', 40, 38.5), 'placement')
        for op in ('spec_expert_placement_balanced', 'csa_m1_list_in_card_memory', 'routed_experts'):
            self.assertNotEqual(s.kind_of(op, 40, 38.5), 'placement', op)

    def test_history_is_complete(self):
        h = s.load()
        for e in h['whole_step']:
            self.assertIn(e['kind'], s.KINDS)
            self.assertTrue(e['source'] and s.claimed(e) > 0, e['id'])
        self.assertIn('held_out', s.backtest(h))
        self.assertIn('leave_one_out', s.report(h))
