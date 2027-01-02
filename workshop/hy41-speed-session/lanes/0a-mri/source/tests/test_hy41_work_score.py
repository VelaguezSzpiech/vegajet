# SPDX-License-Identifier: AGPL-3.0-only
"""CPU calibration regression. No simulator, GPU or model files required."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import hy41_work_score as score


def sample(us, work, publish=False, groups=10, version='a'):
    return dict(times={'stock': us}, counters=dict(dram_b=work * score.CLOCK * score.DRAM,
                l2_b=0, l1_b=0, alu=0, lds=0, ta=0), publication=publish,
                version=version, grid=[groups * 64, 1, 1], block=[64, 1, 1], object='object', name='k')


class WorkScore(unittest.TestCase):
    def test_abi_exit(self):
        seq = [('s_endpgm', ''), ('s_waitcnt', 'vmcnt(2)'), ('ds_write_b128', ''),
               ('s_waitcnt', 'lgkmcnt(0)'), ('s_barrier', '')]
        self.assertTrue(score.publication(seq))
        self.assertFalse(score.publication(seq[:-1] + [('s_waitcnt', 'vmcnt(0)'), seq[-1]]))
        self.assertFalse(score.publication([seq[-1]] + seq))

    def test_order_and_overlap(self):
        old = [sample(25, 16)]
        self.assertEqual(score.compare(old, [sample(20, 16)]), (25, 25))
        self.assertEqual(score.compare(old, [sample(20, 16, True)]), (25, 25 - score.TRIP_US))
        self.assertEqual(score.compare(old, [sample(24.9, 16, True)]), (25, 24.9))
        self.assertEqual(score.compare(old, [sample(20, 14)]), (25, 23))
        self.assertEqual(score.compare(old, [sample(28, 17)]), (25, 28))
        with self.assertRaises(ValueError):
            score.compare(old, [sample(25, 16, version='b')])
        with self.assertRaises(ValueError):
            score.compare(old, [sample(float('nan'), 16)])

    def test_transfer(self):
        old = [sample(12, 8), sample(24, 20)]
        new = [sample(16, 13, groups=15), sample(18, 15, groups=5)]
        self.assertEqual(score.compare(old, new, transfer=True), (36, 34))
        with self.assertRaises(ValueError):
            score.compare(old, old, transfer=True)
        with self.assertRaises(ValueError):
            score.compare(old, [new[0], dict(new[1], object='different')], transfer=True)

    def test_fixed_rank(self):
        pairs = [(r, 1, [sample(t, 6)], [sample(t, 6)]) for r, t in [(0, 10), (1, 12), (0, 14), (1, 9)]]
        self.assertEqual(score.aggregate(pairs), (24, 24))

    def test_climb22_and_31(self):
        path = Path(__file__).with_name('hy41_work_score_cases.json')
        cases = json.loads(path.read_text())
        expected = {'qk': 0, 'gu': -13, 'va3t2': 0, 'va3o': 0, 'va3v': 0, 'va3f': 0, 'va3p': 0}
        self.assertEqual(set(cases['pairs']), set(expected))
        self.assertEqual(cases['version'], 'd6476e8ccf61')

        def record(data):
            us, published, *work = data
            self.assertEqual(len(work), len(cases['fields']))
            return {'version': cases['version'], 'times': {'stock': us}, 'publication': published,
                    'counters': dict(zip(cases['fields'], work))}
        for name, rows in cases['pairs'].items():
            with self.subTest(case=name):
                pairs = [(r, w, [record(a)], [record(b)]) for r, w, a, b in rows]
                base, after = score.aggregate(pairs)
                self.assertAlmostEqual(after - base, expected[name], delta=5)


if __name__ == '__main__':
    unittest.main()
