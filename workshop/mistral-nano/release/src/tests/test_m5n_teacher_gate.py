# SPDX-License-Identifier: AGPL-3.0-only
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools/m5n"))
from teacher_gate import compare, passes_teacher


class TeacherGateTest(unittest.TestCase):
    def test_quality_boundaries(self):
        self.assertTrue(passes_teacher(634, 0.004999))
        self.assertFalse(passes_teacher(634, 0.005))
        self.assertFalse(passes_teacher(633, 0))
        self.assertTrue(passes_teacher(615, 0.015, turbo=True))
        self.assertFalse(passes_teacher(614, 0.001, turbo=True))
        self.assertFalse(passes_teacher(640, 0.015001, turbo=True))
        for value in (float("nan"), float("inf"), -float("inf")):
            self.assertFalse(passes_teacher(640, value, turbo=True))

    def test_full_trace_order(self):
        truth = np.arange(640) % 2
        ref = np.eye(2)[truth]
        reverse = np.arange(639, -1, -1)
        expected = (ref, np.arange(640))
        self.assertEqual(compare(expected, (ref[::-1], reverse), truth), (640, 0, 0, 0))
        test = ref.copy()
        test[0] = test[1]
        hits, mean, peak, diff = compare(expected, (test, expected[1]), truth)
        self.assertEqual((hits, diff), (639, 1))
        self.assertAlmostEqual(mean * 640, peak)
        self.assertAlmostEqual(peak, np.tanh(0.5))
        with self.assertRaises(ValueError):
            compare(expected, expected, 1 - truth)
        test[0, 0] = np.nan
        with self.assertRaises(ValueError):
            compare(expected, (test, expected[1]), truth)


if __name__ == "__main__":
    unittest.main()
