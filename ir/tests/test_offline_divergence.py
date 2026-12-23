# SPDX-License-Identifier: AGPL-3.0-only
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ir.offline_divergence import Sample, compare

class DivergenceTest(unittest.TestCase):
    def test_distinct_outputs_localize_and_missing_output_misaligns(self):
        a = Sample(0, 3, 2, 7, b'\x00', output=0)
        b = Sample(0, 3, 2, 7, b'\x00', output=1)
        changed = Sample(0, 3, 2, 7, b'\x04', output=1)
        result = compare([a, b], [a, changed], enabled=True)
        self.assertEqual((result.status, result.key, result.byte, result.bit),
                         ('different', (0, 3, 2, 7, 1), 0, 2))
        self.assertEqual(compare([a, b], [a], enabled=True).status, 'misaligned')

    def test_mixed_implicit_and_explicit_outputs_rejected(self):
        implicit = Sample(0, 0, 0, 0, b'x')
        explicit = Sample(0, 0, 0, 0, b'x', output=0)
        for samples in ([implicit, explicit], [explicit, implicit]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                compare(samples, samples, enabled=True)

    def test_incomplete_input_containers_are_rejected(self):
        a = Sample(0, 0, 0, 0, b'x')
        for left, right in ((None, [a]), ([a], None)):
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                compare(left, right, enabled=True)

    def test_output_identity_boundaries(self):
        implicit = Sample(0, 0, 0, 0, b'x')
        a = Sample(0, 0, 0, 0, b'x', output=0)
        b = Sample(0, 0, 0, 0, b'x', output=1)
        self.assertEqual(compare([a, b], [a, b], enabled=True).status, 'equal')
        for left, right in (([a, b], [b, a]), ([implicit], [a]),
                            ([a], [b])):
            self.assertEqual(compare(left, right, enabled=True).status, 'misaligned')
        for output in (-1, True, 1.0, '1'):
            bad = Sample(0, 0, 0, 0, b'x', output=output)
            with self.subTest(output=output), self.assertRaises(ValueError):
                compare([bad], [bad], enabled=True)
        with self.assertRaises(ValueError):
            compare([a, a], [a, a], enabled=True)
        # An implicit sample is unambiguous when it belongs to another op.
        other = Sample(0, 0, 0, 1, b'x')
        self.assertEqual(compare([a, other], [a, other], enabled=True).status, 'equal')

    def test_injected_bit_at_aligned_boundary(self):
        a = [Sample(0, 3, 2, 7, b'\x00\x10')]
        b = [Sample(0, 3, 2, 7, b'\x00\x14')]
        result = compare(a, b, enabled=True)
        self.assertEqual((result.status, result.key, result.byte, result.bit),
                         ('different', (0, 3, 2, 7), 1, 2))

    def test_mask_bit_and_ignored_data(self):
        a = Sample(1, 2, 0, 3, b'\x00', b'\x01')
        self.assertEqual(compare([a], [Sample(1, 2, 0, 3, b'\x80', b'\x01')], enabled=True).status, 'equal')
        r = compare([a], [Sample(1, 2, 0, 3, b'\x00', b'\x05')], enabled=True)
        self.assertEqual((r.status, r.detail, r.byte, r.bit), ('different', 'mask', 0, 2))

    def test_missing_empty_reordered_and_extent_are_not_equal(self):
        a = Sample(0, 0, 0, 1, b'\x00')
        b = Sample(0, 0, 1, 1, b'\x00')
        for left, right in [([], []), ([a], []), ([a, b], [b, a]),
                            ([a], [Sample(0, 0, 0, 1, b'\x00\x00')])]:
            with self.subTest(left=left, right=right):
                self.assertEqual(compare(left, right, enabled=True).status, 'misaligned')

    def test_default_off_does_not_touch_inputs(self):
        self.assertEqual(compare(None, None).status, 'disabled')

    def test_reject_invalid_and_duplicate_samples(self):
        a = Sample(0, 0, 0, 0, b'\x00')
        for samples in ([a, a], [Sample(-1, 0, 0, 0, b'\x00')],
                        [Sample(0, 0, 0, 0, b'\x00', b'')],
                        [Sample(0, 0, 0, 0, b'')],
                        [a] * 4097, [Sample(0, 0, 0, 0, b'x' * (16 * 1024 * 1024 + 1))]):
            with self.subTest(length=len(samples)):
                with self.assertRaises(ValueError):
                    compare(samples, [a], enabled=True)

    def test_first_mismatch_and_alignment_validation(self):
        a = Sample(0, 0, 0, 0, b'\x00')
        b = Sample(0, 0, 0, 1, b'\x00')
        changed = Sample(0, 0, 0, 0, b'\x28')
        r = compare([a, b], [changed, b], enabled=True)
        self.assertEqual((r.key, r.byte, r.bit), (a.key, 0, 3))
        self.assertEqual(compare([a, b], [changed, Sample(0, 0, 1, 1, b'\x00')], enabled=True).status, 'misaligned')

if __name__ == '__main__':
    unittest.main()
