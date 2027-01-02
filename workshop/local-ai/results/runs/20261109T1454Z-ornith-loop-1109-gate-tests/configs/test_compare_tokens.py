import json
import tempfile
import unittest
from pathlib import Path

from scripts.compare_tokens import compare


class CompareTokensTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ref = self.root / "ref"
        self.cand = self.root / "cand"
        self.ref.mkdir()
        self.cand.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, directory, samples):
        (directory / "tokens.json").write_text(json.dumps({"schema": 1, "samples": samples}))

    @staticmethod
    def item(ids, finish="stop", tf=None):
        result = {"token_ids": ids, "finish_reason": finish}
        if tf is not None:
            result["teacher_forced_top1_ids"] = tf
        return result

    def test_cross_engine_requires_teacher_forced_predictions(self):
        self.put(self.ref, {"R2": self.item(list(range(100)))})
        self.put(self.cand, {"R2": self.item(list(range(100)))})
        rows, failures = compare(self.ref, self.cand, ["R2"], 32, .90, False)
        self.assertIsNone(rows[0][4])
        self.assertTrue(any("teacher_forced_top1_ids" in f for f in failures))

    def test_short_identical_output_fails_gate(self):
        ids = list(range(12))
        self.put(self.ref, {"R2": self.item(ids)})
        self.put(self.cand, {"R2": self.item(ids, tf=ids)})
        rows, failures = compare(self.ref, self.cand, ["R2"], 32, .90, False)
        self.assertEqual(rows, [])
        self.assertTrue(any("too short" in f for f in failures))

    def test_truncated_samples_fail(self):
        ids = list(range(64))
        self.put(self.ref, {"R2": self.item(ids, "length")})
        self.put(self.cand, {"R2": self.item(ids, tf=ids)})
        _, failures = compare(self.ref, self.cand, ["R2"], 32, .90, False)
        self.assertTrue(any("truncated" in f for f in failures))

    def test_teacher_forced_threshold_is_distinct_from_generated_prefix(self):
        ref_ids = list(range(100))
        cand_ids = ref_ids[:40] + list(range(200, 260))
        tf_ids = ref_ids[:89] + list(range(300, 311))
        self.put(self.ref, {"R2": self.item(ref_ids)})
        self.put(self.cand, {"R2": self.item(cand_ids, tf=tf_ids)})
        rows, failures = compare(self.ref, self.cand, ["R2"], 32, .90, False)
        self.assertEqual(rows[0][3], 40)
        self.assertEqual(rows[0][4], .89)
        self.assertTrue(any("teacher-forced top-1 agreement" in f for f in failures))

    def test_exact_mode_requires_identical_ids(self):
        self.put(self.ref, {"R2": self.item(list(range(40)) )})
        self.put(self.cand, {"R2": self.item(list(range(39)) + [99])})
        _, failures = compare(self.ref, self.cand, ["R2"], 32, .90, True)
        self.assertTrue(any("not exactly equal" in f for f in failures))

    def test_text_only_legacy_artifacts_fail_closed(self):
        (self.ref / "R2.txt").write_text("same text")
        (self.cand / "R2.txt").write_text("same text")
        with self.assertRaisesRegex(ValueError, "tokens.json"):
            compare(self.ref, self.cand, ["R2"], 32, .90, False)


if __name__ == "__main__":
    unittest.main()
