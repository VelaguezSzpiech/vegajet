# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
import csv
import io
import itertools
import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rerouted_route_coverage as coverage
import rerouted_expert_replay as teacher


def write_mri(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames="trace batch layer card rows distinct picks busiest route".split())
        writer.writeheader()
        writer.writerows(rows)


def mri_rows():
    rows = []
    for case, ids in (("train", [[0, 1], [1, 2]]), ("test", [[2, 4], [4, 5]])):
        c = Counter(itertools.chain.from_iterable(ids))
        for card in range(3):
            rows.append(dict(trace=case, batch=0, layer=3, card=card, rows=2, distinct=len(c),
                             picks=4, busiest=2, route=" | ".join(" ".join(map(str, r)) for r in ids)))
    return rows


class Coverage(unittest.TestCase):
    def run_mri(self, rows, train=None, held=None):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"routes.csv"
            write_mri(p, rows)
            return coverage.screen(p, 6, 2, 3, train or ["train"], held or ["test"], [20])

    def test_equal_frequency_cut_bounds_match_brute_force(self):
        for train in (Counter(), Counter({0: 2, 1: 4, 2: 1}), Counter({e: 3 for e in range(6)})):
            test = Counter({0: 10, 2: 4, 3: 7, 5: 1})
            for cut in (1, 2, 3):
                candidates = list(itertools.combinations(range(6), cut))
                def weight(h, c): return sum(c[i] for i in h)
                best = min(weight(h, train) for h in candidates)
                allowed = [h for h in candidates if weight(h, train) == best]
                observed = [weight(h, test) for h in allowed]
                self.assertEqual(coverage.sensitivity(train, test, 6, cut),
                                 (min(observed), max(observed), len(allowed) > 1))

    def test_real_mri_cli_rejects_triple_count_and_excludes_draft(self):
        root = Path(__file__).resolve().parents[1]
        args = [str(root/"workshop/mri/all-engines-20261227/nano/mri_experts.csv"),
                "--expert-count", "512", "--top-k", "10", "--tp", "3",
                "--calibration-trace", "nano-read-1-600", "--heldout-trace", "nano-decode-4-8000",
                "--heldout-trace", "nano-draft-4-8000"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(coverage.main(args), 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["validated_records"], {"rank_records": 255, "backbone_groups": 84,
                                                    "excluded_negative_layer_groups": 1})
        r = data["heldout"]["nano-decode-4-8000"]
        self.assertEqual((r["original_picks"], r["original_union_mean"], r["original_union_max"]), (1120, 35.75, 40))
        c = r["cut_sensitivity"][0]
        self.assertEqual((c["cutoff_tied_layers"], c["original_picks_hit_min"], c["original_picks_hit_max"]),
                         (28, 0, 669))

    def test_rejects_divergent_replicas_missing_ranks_and_bad_counters(self):
        for mutate in ("missing", "extra", "diverge", "counter", "duplicate-id"):
            rows = mri_rows()
            if mutate == "missing":
                rows.pop()
            elif mutate == "extra":
                rows.append(dict(rows[-1]))
            elif mutate == "diverge":
                rows[-1]["route"] = "2 4|4 3"
            elif mutate == "counter":
                rows[-1]["distinct"] = 4
            else:
                rows[-1]["route"] = "2 2|4 5"
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.run_mri(rows)

    def test_disjoint_traces_and_matched_layers_required(self):
        with self.assertRaises(ValueError):
            self.run_mri(mri_rows(), held=["train"])
        rows = mri_rows()
        for row in rows:
            if row["trace"] == "test":
                row["layer"] = 2
        with self.assertRaises(ValueError):
            self.run_mri(rows)
        with self.assertRaises(ValueError):
            self.run_mri(mri_rows(), held=["absent"])


def capture_rows():
    def row(split, source, cohort, expert, ref):
        order = [expert] + [e for e in range(10) if e != expert]
        return dict(split=split, batch=source, cohort=cohort, source_id=source, candidates=[
            dict(expert=e, gate=1, output=[ref if e == expert else 0]) for e in order])
    return ([row("calibration", "cal-" + str(i), "code", i, 1) for i in range(9)]
            + [row("heldout", "code-" + str(i), "code", 0, 1000) for i in range(3)]
            + [row("heldout", "chat-" + str(i), "chat", 9, 10) for i in range(3)])


class StratifiedTeacher(unittest.TestCase):
    def cli(self, rows, flags):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"rows.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            out, err = io.StringIO(), io.StringIO()
            args = [str(p), "--expert-count", "10", "--top-k", "1", "--passes", "0", "--drop-percent", "10", *flags]
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = teacher.main(args)
            return rc, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()

    def test_bad_chat_fails_even_when_pooled_and_named_code_pass(self):
        rc, data, _ = self.cli(capture_rows(), ["--require-cohort", "code", "--max-heldout-relative-l2", "0.05"])
        x = data["results"][0]
        self.assertEqual(rc, 1)
        self.assertLess(x["refined"]["heldout"]["relative_l2"], 0.05)
        self.assertEqual(x["refined"]["heldout_by_cohort"]["chat"]["relative_l2"], 1.0)
        self.assertEqual(x["heldout_screen"]["failed_cohorts"], ["chat"])

    def test_insufficient_or_missing_domain_rejects(self):
        rc, data, _ = self.cli(capture_rows()[:-1], ["--require-cohort", "math", "--max-heldout-relative-l2", "2"])
        self.assertEqual(rc, 1)
        gate = data["results"][0]["heldout_screen"]
        self.assertEqual((gate["failed_cohorts"], gate["missing_cohorts"]), (["chat"], ["math"]))

    def test_disjoint_source_gate_before_scoring(self):
        flags = ["--require-cohort", "code", "--max-heldout-relative-l2", "2"]
        for mutation in ("duplicate", "absent"):
            rows = capture_rows()
            if mutation == "absent":
                del rows[-1]["source_id"]
            else:
                rows[-1]["source_id"] = "cal-0"
            self.assertEqual(self.cli(rows, flags)[0], 2)

    def test_no_default_promotion_or_quality_pass(self):
        self.assertEqual(self.cli(capture_rows(), [])[1]["results"][0]["heldout_screen"]["status"], "not_assessed")
        rc, data, _ = self.cli(capture_rows(), ["--require-cohort", "code", "--require-cohort", "chat",
                                                "--max-heldout-relative-l2", "1"])
        self.assertEqual(rc, 0)
        self.assertEqual(data["results"][0]["heldout_screen"]["status"], "pass_layer_only")


if __name__ == "__main__":
    unittest.main()
