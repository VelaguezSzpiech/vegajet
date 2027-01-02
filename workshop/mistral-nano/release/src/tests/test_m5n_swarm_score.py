# SPDX-License-Identifier: AGPL-3.0-only
import pathlib
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools/m5n"))
from swarm_score import cohort, score, visible


class ScoreTest(unittest.TestCase):
    tok = SimpleNamespace(eos=2, special={"[THINK]": 34, "[/THINK]": 35})

    def setUp(self):
        self.rows = [dict(id=i, lane=i, prompt_tokens=250007, cached_tokens=249984,
                          lanes=10, chunk=32, prefill_ms=20, decode_ms=2550,
                          ids=[34] + [5]*202 + [35] + [9]*51 + [2]) for i in range(10)]

    def test_denominator(self):
        self.rows[0]["decode_ms"] *= 2
        self.rows[1]["ids"] = [34] + [7]*255
        data = score(self.rows, tok=self.tok)
        self.assertEqual((data["median"], data["slowest"]), (100, 50))
        self.assertEqual((data["visible"], data["visible_min"]), (20, 0))
        self.assertEqual(visible([9, 2], self.tok), 1)

    def test_reject_short_duplicate_and_invalid(self):
        for change in (dict(ids=[9]*64), dict(id=1), dict(lane=1), dict(chunk=64),
                       dict(prompt_tokens=143479), dict(prompt_tokens=250800),
                       dict(decode_ms=float("nan")), dict(cached_tokens=250100)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                score([{**self.rows[0], **change}, *self.rows[1:]], tok=self.tok)

    def test_metrics(self):
        rows = [dict(id=i, generated=256, prompt=250100, visible=51, cached=249984,
                     prefill_ms=i, decode_ms=2550) for i in range(10)]
        self.assertEqual(score(rows)["read_ms"], 4.5)
        self.assertEqual(score(rows)["visible"], 20)
        with self.assertRaises(ValueError):
            score(rows[:9])

    def test_live_metrics(self):
        rows = [dict(id=20+i, lane=i, lanes=10, chunk=32, generated=256,
                     prompt=250020, visible=10, cached=249984, prefill_ms=40,
                     decode_ms=2800, sent_ns=(i+1)*1000000, done_ns=3000000000,
                     k_hist=[65, 80, 10, 0], accepted=100,
                     steps_by_rows=[0]*14 + [155] + [0]*15) for i in range(10)]
        result = score(rows)
        self.assertEqual(result["request_overlap_ms"], 2990)
        self.assertAlmostEqual(result["tokens_per_round"], 255 / 155)
        for change in (dict(lane=2), dict(lanes=8), dict(chunk=64), dict(accepted=99),
                       dict(steps_by_rows=[0]*30), dict(steps_by_rows=[155]),
                       dict(sent_ns=None), dict(done_ns=10000000), dict(k_hist=[1]),
                       dict(k_hist=[65, 79, 10, 1]), dict(k_hist=[-1, 150, 6, 0])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                score([{**rows[0], **change}, *rows[1:]])

    def test_cohort(self):
        for metrics, mark in ((True, "BEGIN 10 2"), (False, "ROUND 1"),
                              (False, "Q8RECALL"), (False, "TEACH x"), (False, "CLOCKS 1")):
            tag = "NANO_METRICS " if metrics else "VJ_M5N_RESULT "
            batch = [tag + '{"id":0}'] * 10
            log = batch + [mark] + batch
            self.assertEqual(len(cohort(log, 11, metrics)), 10)
            for first in (2, 12):
                with self.assertRaises(ValueError):
                    cohort(log, first, metrics)


if __name__ == "__main__":
    unittest.main()
