# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only measured AutoCut adapter/format integration tests."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.score import score_problems  # noqa: E402

FIXTURES = ROOT / "tests/fixtures/autocut"
EXE = ""


class AutoCutCLI(unittest.TestCase):
    def run_cut(self, *args, rc=None):
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("VEGAJET_"):
                del env[key]
        env["VJ_GPU_DEVICES"] = "not-a-device"
        result = subprocess.run([EXE, "autocut", "--cards", "mi50-32:1", *map(str, args)],
                                text=True, capture_output=True, env=env, timeout=30)
        if rc is not None:
            self.assertEqual(result.returncode, rc, result.stdout + result.stderr)
        return result

    def assert_source(self, result, source):
        self.assertIn(result.returncode, (0, 1), result.stderr)
        doc = json.loads(result.stdout)
        self.assertEqual(doc["autocut"]["quality_source"], source)
        explanation = doc["autocut"]["explanation"]
        self.assertIn("Quality retention source: " + source, explanation)
        self.assertIn("quality-first counterfactual (speed floor waived)", explanation)
        self.assertIn("speed-first counterfactual (quality floor waived)", explanation)
        self.assertIn("KLD/task gates unverified", explanation)
        for plan in (doc["plan"], doc["autocut"]["quality_first"], doc["autocut"]["speed_first"]):
            self.assertFalse(plan["quality_measured"])
            self.assertFalse(plan["placement_ready"])
        return doc

    def test_source_and_counterfactuals(self):
        estimated = self.assert_source(self.run_cut("--explain", "--json"), "estimate")
        measured = self.assert_source(self.run_cut("--score", FIXTURES / "valid.vjscore", "--json"), "measured")
        self.assertEqual(measured["autocut"]["model_id"], "synthetic-autocut-test")
        self.assertNotEqual(estimated["plan"], measured["plan"])
        self.assertNotEqual(measured["autocut"]["quality_first"], measured["autocut"]["speed_first"])
        text = self.run_cut("--score", FIXTURES / "valid.vjscore", "--explain")
        self.assertIn("Quality retention source: measured", text.stdout)
        self.assertIn("quality-first counterfactual", text.stdout)
        self.assertIn("speed-first counterfactual", text.stdout)
        self.assertIn("not an executable placement", text.stdout)
        estimated_text = self.run_cut("--explain")
        self.assertIn("Quality retention source: estimate (placeholder polynomial)", estimated_text.stdout)

    def test_fixtures_and_missing_file(self):
        for name in ("valid", "declining"):
            with self.subTest(name=name):
                doc = json.loads((FIXTURES / (name + ".vjscore")).read_text())
                self.assertEqual(score_problems(doc), [])
                self.assert_source(self.run_cut("--score", FIXTURES / (name + ".vjscore"), "--json"), "measured")
        for name in ("non_monotone", "partial", "missing_points", "out_of_range_p", "absent"):
            with self.subTest(name=name):
                result = self.run_cut("--score", FIXTURES / (name + ".vjscore"), "--json", rc=2)
                self.assertIn("VJ_USAGE", result.stderr)
                self.assertNotIn("placeholder polynomial", result.stdout)
        self.run_cut("--score", rc=2)
        self.run_cut("--score", "", "--explain", rc=2)
        self.run_cut(rc=2)

    def run_doc(self, doc, directory, rc=None):
        path = directory / "mutated.vjscore"
        path.write_text(json.dumps(doc))
        return self.run_cut("--score", path, "--json", rc=rc)

    def test_validation_matrix(self):
        original = json.loads((FIXTURES / "valid.vjscore").read_text())
        mutations = {
            "schema": lambda d: d.update(schema="vegajet.vjscore.v2"),
            "metric": lambda d: d["quality_curve"].update(metric="ppl"),
            "empty": lambda d: d["quality_curve"]["fit"].update(knots=[]),
            "duplicate-p": lambda d: d["quality_curve"]["fit"]["knots"][1].__setitem__(0, 0),
            "unordered-p": lambda d: d["quality_curve"]["fit"]["knots"].reverse(),
            "negative-q": lambda d: d["quality_curve"]["fit"]["knots"][2].__setitem__(1, -.1),
            "negative-p": lambda d: d["quality_curve"]["points"][0].update(p=-1),
            "measurement-p-over-100": lambda d: d["quality_curve"]["points"][2].update(p=101),
            "nonfinite": lambda d: d["quality_curve"]["fit"]["knots"][2].__setitem__(1, float("inf")),
            "bool-p": lambda d: d["quality_curve"]["points"][0].update(p=False),
            "string-q": lambda d: d["quality_curve"]["points"][0].update(q="1"),
            "missing-full": lambda d: d["quality_curve"]["points"].pop(1),
            "missing-screen": lambda d: d["quality_curve"]["points"].pop(),
            "full-fit": lambda d: d["quality_curve"]["points"][1].update(q_fit=.8),
            "screen-fit": lambda d: d["quality_curve"]["points"][2].update(q_fit=.8),
            "chosen-p": lambda d: d["quality_curve"].update(chosen_p=101),
        }
        with tempfile.TemporaryDirectory(prefix="autocut-", dir=Path(EXE).parent) as tmp:
            directory = Path(tmp)
            for name, mutate in mutations.items():
                with self.subTest(name=name):
                    doc = copy.deepcopy(original)
                    mutate(doc)
                    self.run_doc(doc, directory, rc=2)
            path = directory / "invalid.vjscore"
            for text in ("{", "[]", '{"schema":"vegajet.vjscore.v1",' + json.dumps(original)[1:],
                         json.dumps(original).replace('"q": 1.0', '"q": 1e999'),
                         json.dumps(original).replace('"p": 0.0', '"p": 00.0')):
                path.write_text(text)
                self.run_cut("--score", path, "--json", rc=2)
            # Raw noisy observations can rise; only the fitted retention is monotone.
            noisy = copy.deepcopy(original)
            noisy["quality_curve"]["points"][2]["q"] = 1.01
            self.assert_source(self.run_doc(noisy, directory), "measured")
            # VJ-206 rounds point q_fit to six places, not fit.knots. Accept PAVA rounding.
            rounded = copy.deepcopy(original)
            for knot in rounded["quality_curve"]["fit"]["knots"]:
                knot[1] = 2 / 3
            for point in rounded["quality_curve"]["points"]:
                point["q_fit"] = round(2 / 3, 6)
            self.assert_source(self.run_doc(rounded, directory), "measured")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    args, remainder = parser.parse_known_args()
    EXE = str(Path(args.exe).resolve())
    unittest.main(argv=[sys.argv[0], *remainder], verbosity=2)
