# SPDX-License-Identifier: AGPL-3.0-only
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from tools.ram_replay import calibration, placement, replay


class TestReplay(unittest.TestCase):
    weights = {(0, i): 9000000 for i in range(4)}

    def run_trace(self, trace, slots=2):
        return replay(trace, self.weights, {(0, 0)}, slots, (4, 1, 4), (10, 5, 10))

    def test_domains(self):
        with TemporaryDirectory() as d:
            a, b = Path(d)/'a', Path(d)/'b'
            a.write_text(''.join(f'0 {j} {j}\n' for j in range(4)))
            b.write_text(''.join(f'0 {j} {4-j}\n' for j in range(4)))
            self.assertEqual(calibration([a, b], self.weights), {k: 4 for k in self.weights})
            b.write_text('0 0 1\n')
            with self.assertRaises(ValueError):
                calibration([a, b], self.weights)

    def test_hot(self):
        counts = {k: k[1] for k in self.weights}
        self.assertEqual(placement(self.weights, counts, 10000000), {(0, 3)})

    def test_union(self):
        result = self.run_trace(['0 0 0 1', '0 0 1 2', '1 0 1 3', '2 0 2'])
        self.assertEqual(result['requests'], 6)
        self.assertEqual(result['misses'], 4)
        self.assertEqual(result['MB_step'], 12)
        self.assertAlmostEqual(result['transfer_ms_step'], 1.6/3)

    def test_invalid(self):
        for trace in [[], ['0 0 1 2 3'], ['0 0 1 1'], ['0 1 1'], ['1 0 1', '0 0 1']]:
            with self.assertRaises(ValueError):
                self.run_trace(trace)


if __name__ == '__main__':
    unittest.main()
