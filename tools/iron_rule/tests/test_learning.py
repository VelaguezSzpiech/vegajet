import json
from pathlib import Path
import tempfile
import unittest

from engine import learning as L

ROOT = Path(__file__).resolve().parents[1]
EV = 'docs/IRON_RULE_ARCHITECTURE_AND_MEGA_BUILD.md'


def obs(i, mech='fusion_chain', pred=-1.0, got=0.0, **kw):
    e = dict(id=str(i), date='2026-12-21', mechanism=mech, workload='raw_m1', outcome='completed', evidence=EV,
             lesson='x', predicted_delta_ms=pred, control_ms=15.0, candidate_ms=15.0+got, noise_ms=0.1)
    e.update(kw)
    return e


class Learning(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'l.jsonl'

    def test_no_evidence_is_the_formula(self):
        f = L.forecast([(['fusion_chain'], -2.0, [])], 15.0, rows=[])
        self.assertAlmostEqual(f['learned_delta_ms'], -2.0)
        self.assertTrue(any('no live run' in w for w in f['warnings']))

    def test_converges_to_reality_and_narrows(self):
        prev = L.posterior([], 'fusion_chain')
        for n in range(1, 30):
            now = L.posterior([obs(i, got=-0.2) for i in range(n)], 'fusion_chain')
            self.assertLess(now['r'], prev['r']); self.assertLess(now['sd'], prev['sd'])
            prev = now
        self.assertAlmostEqual(prev['r'], 0.2, delta=0.05)

    def test_noisy_run_teaches_less(self):
        a = L.posterior([obs(1)], 'fusion_chain')['r']
        b = L.posterior([obs(1, noise_ms=3.0)], 'fusion_chain')['r']
        self.assertLess(a, b)

    def test_unusable_failed_and_other_classes_do_not_move_ratio(self):
        rows = [obs(1, usable=False, why_unusable='lost'), obs(2, mech='dynamic_k'),
                obs(3, outcome='failed', failure=dict(kind='hang', cause='unknown', where='rank 0'))]
        self.assertEqual(L.posterior(rows, 'fusion_chain')['runs'], 0)

    def test_failed_flag_warns(self):
        row = obs(3, outcome='failed', failure=dict(kind='hang', cause='unknown', where='rank 0'), flags=['VJ_X=1'])
        self.assertTrue(any('VJ_X' in w for w in L.forecast([(['none'], -1.0, ['VJ_X'])], rows=[row])['warnings']))

    def test_backtest_uses_only_earlier_runs(self):
        r = L.report([obs(1, got=0.0), obs(2, got=0.0)])
        self.assertEqual([t['prior_runs'] for t in r['next_run_tests']], [0, 1])
        self.assertAlmostEqual(r['next_run_tests'][0]['learned_ms'], -1.0)
        self.assertLess(r['accuracy']['learned_mean_abs_error_ms'], r['accuracy']['formula_mean_abs_error_ms'])
        self.assertIn('too few', r['accuracy']['conclusion'])

    def test_ledger_detects_edits_and_duplicates_and_is_atomic(self):
        self.assertEqual(L.record([obs(1), obs(2)], self.path), 2)
        with self.assertRaises(ValueError):
            L.record([obs(3), obs(1)], self.path)
        self.assertEqual(len(L.load(self.path)), 2)
        text = self.path.read_text()
        self.path.write_text(text.replace('15.0', '14.0', 1))
        with self.assertRaises(L.LedgerError):
            L.load(self.path)
        self.path.write_text(text.splitlines(True)[1])
        with self.assertRaises(L.LedgerError):
            L.load(self.path)

    def test_correction_supersedes(self):
        L.record([obs(1, got=5.0)], self.path); L.record([obs(2, got=-1.0, supersedes='1')], self.path)
        self.assertEqual([e['id'] for e in L._live(L.load(self.path))], ['2'])

    def test_bad_observations_refused(self):
        for bad in (dict(noise_ms=None), dict(candidate_ms=float('nan')), dict(mechanism='magic'), dict(outcome='failed'),
                    dict(evidence='nope.json'), dict(usable=False), dict(extra=1), dict(control_ms=None)):
            with self.subTest(bad), self.assertRaises(ValueError):
                L.record([obs(1, **bad)], self.path)

    def test_shipped_ledger_is_intact(self):
        self.assertGreater(len(L.load()), 10)


if __name__ == '__main__':
    unittest.main()
