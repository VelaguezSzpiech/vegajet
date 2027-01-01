import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ornith_trace_window import summarize


def row(start, end, name):
    return dict(Kind='KERNEL_DISPATCH', Start_Timestamp=str(start),
                End_Timestamp=str(end), Kernel_Name=name)


class TraceWindowTests(unittest.TestCase):
    def test_overlap_clipping_and_gap_are_not_added_as_wall_time(self):
        result = summarize([row(0, 20, 'wait'), row(10, 30, 'compute'),
                            row(40, 60, 'compute')], 5, 50, 3)
        self.assertEqual(result['kernel_union_ms'], 35 / 1e6)
        self.assertEqual(result['summed_kernel_ms'], 45 / 1e6)
        self.assertEqual(result['no_traced_kernel_ms'], 10 / 1e6)
        self.assertEqual(result['boundary_clipped_dispatches'], 2)

    def test_empty_or_invalid_evidence_refused(self):
        for rows, start, end, tokens in [([], 0, 10, 1),
                ([row(8, 2, 'bad')], 0, 10, 1), ([], 0, 10, 0),
                ([], 10, 5, 1)]:
            with self.subTest(rows=rows, tokens=tokens, start=start):
                with self.assertRaises(ValueError):
                    summarize(rows, start, end, tokens)


if __name__ == '__main__':
    unittest.main()
