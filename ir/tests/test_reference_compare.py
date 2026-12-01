# SPDX-License-Identifier: AGPL-3.0-only
"""Guard the cross-platform reference comparison contract, including negatives."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from ir_ref_gen import compare_fixture, np


class FixtureComparison(unittest.TestCase):
    def compare(self, name, actual, expected, accepted=False):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(actual)
            golden = Path(root) / 'golden'
            golden.write_bytes(expected)
            if accepted:
                compare_fixture(path, golden)
            else:
                with self.assertRaises(ValueError):
                    compare_fixture(path, golden)

    def test_exact_inputs(self):
        self.compare('weights.bin', b'abc', b'abc', accepted=True)

    def test_f32_roundoff(self):
        original = np.array([0., 1., -1.], dtype='<f4')
        for name in ('dense/logits.bin', 'rope/yarn.bin'):
            self.compare(name, (original + np.float32(1e-6)).tobytes(),
                         original.tobytes(), accepted=True)

    def test_logit_regression(self):
        self.compare('logits.bin', np.array([1e-4], dtype='<f4').tobytes(), b'\0' * 4)

    def test_input_bit_drift(self):
        for name in ('weights.bin', 'tokens.bin', 'rope/yarn_positions.bin', 'config.json'):
            self.compare(name, b'\1\0\0\0', b'\0' * 4)

    def test_extent_drift(self):
        self.compare('logits.bin', b'\0' * 8, b'\0' * 4)

    def test_nonfinite_drift(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            raw = np.array([value], dtype='<f4').tobytes()
            self.compare('logits.bin', raw, b'\0' * 4)
            self.compare('logits.bin', raw, raw)


if __name__ == '__main__':
    unittest.main()
