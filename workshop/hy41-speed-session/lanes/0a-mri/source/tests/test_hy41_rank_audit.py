# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only regression tests for fixed-rank timing and DS permutation checks."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from hy41_rank_audit import reconcile
from hy41_sim_isa_check import unsupported


class RankAudit(unittest.TestCase):
    def setUp(self):
        self.rows = [f'MRI layer=1 part={part} card={c} us={us} launches=1\n'
                     for part, times in [('a', [6, 3, 3]), ('b', [3, 6, 6])]
                     for c, us in enumerate(times)]

    def test_skew(self):
        self.assertEqual(reconcile(self.rows, 7), ([9, 9, 9], 12, 1, {'a': 3, 'b': 4}))

    def test_window(self):
        window = [line.rstrip() + ' at=55\n' for line in self.rows]
        self.assertEqual(reconcile(window + self.rows, 7, '55'), reconcile(self.rows, 7))

    def test_invalid(self):
        for rows in [[], self.rows[:-1], self.rows + self.rows,
                     [line.replace('card=2', 'card=3') for line in self.rows],
                     [line.replace('us=6', 'us=nan') for line in self.rows],
                     [self.rows[0].replace('launches=1', 'launches=2')] + self.rows[1:]]:
            with self.assertRaises(ValueError):
                reconcile(rows, 7)

    def test_permutation(self):
        bad = [(0x120, 'ds_bpermute_b32', 'v7, v6, v2 offset:208'),
               (0x160, 'ds_permute_b32', 'v7, v6, v2 offset:0x10')]
        ok = [(0x140, 'ds_bpermute_b32', 'v6, v7, v2'),
              (0x170, 'ds_swizzle_b32', 'v6, v7 offset:208'),
              (0x180, 'ds_permute_b32', 'v7, v6, v2 offset:0')]
        self.assertEqual(list(unsupported(ok + bad)), bad)


if __name__ == '__main__':
    unittest.main()
