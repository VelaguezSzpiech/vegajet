# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for the vj-eval harness (KLD, suite, screening, compare)."""

import copy
import json
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

from eval.kld import compare_dumps, load_dump, run_kld  # noqa: E402
from eval.suite import compare_reports, markdown_report, wilson_interval  # noqa: E402
from eval.tasks import TASKS, build_items, grade, select_items  # noqa: E402
from eval.vj_eval import main as vj_main  # noqa: E402
from mock_v1_server import MockV1Server  # noqa: E402


def _record(record_id, probabilities):
    return {
        "id": record_id,
        "top_logprobs": [{"token": token, "logprob": math.log(prob)} for token, prob in probabilities.items()],
    }


def perfect_responder(items):
    answers = {
        item.prompt: json.dumps(item.answer) if item.grader == "tool_json" else str(item.answer) for item in items
    }

    def responder(payload):
        prompt = payload["messages"][-1]["content"]
        return answers.get(prompt, "unknown")

    return responder


class KldTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def write(self, name, records):
        path = self.path(name)
        with open(path, "w", encoding="utf-8") as handle:
            if name.endswith(".jsonl"):
                for record in records:
                    handle.write(json.dumps(record) + "\n")
            else:
                json.dump(records, handle)
        return path

    def test_identical_dump_is_zero(self):
        records = [_record("p0", {"a": 0.7, "b": 0.3}), _record("p1", {"x": 0.9, "y": 0.1})]
        report = compare_dumps(records, copy.deepcopy(records), iterations=100)
        self.assertEqual(report["n_positions"], 2)
        self.assertAlmostEqual(report["mean_kld"], 0.0, places=12)
        self.assertAlmostEqual(report["p99_kld"], 0.0, places=12)
        self.assertEqual(report["top1_agreement"], 1.0)

    def test_shifted_topk_matches_hand_computation(self):
        ref = [_record("p0", {"a": 0.7, "b": 0.3})]
        cand = [_record("p0", {"a": 0.5, "b": 0.5})]
        expected = 0.7 * math.log(0.7 / 0.5) + 0.3 * math.log(0.3 / 0.5)
        report = compare_dumps(ref, cand, iterations=50)
        self.assertAlmostEqual(report["mean_kld"], expected, places=9)
        self.assertAlmostEqual(report["mean_kld_bits"], expected / math.log(2), places=9)

    def test_logits_and_topk_agree(self):
        ref = [{"id": "p0", "logits": [math.log(0.7), math.log(0.3)], "tokens": ["a", "b"]}]
        cand = [{"id": "p0", "logits": [math.log(0.5), math.log(0.5)], "tokens": ["a", "b"]}]
        expected = 0.7 * math.log(0.7 / 0.5) + 0.3 * math.log(0.3 / 0.5)
        self.assertAlmostEqual(compare_dumps(ref, cand, iterations=50)["mean_kld"], expected, places=9)

    def test_missing_id_is_an_error(self):
        with self.assertRaises(ValueError):
            compare_dumps([_record("p0", {"a": 1.0})], [_record("p1", {"a": 1.0})], iterations=10)

    def test_jsonl_loading_and_threshold_cli(self):
        ref = self.write("ref.jsonl", [_record("p0", {"a": 0.9, "b": 0.1})])
        cand = self.write("cand.json", [_record("p0", {"a": 0.5, "b": 0.5})])
        self.assertEqual(len(load_dump(ref)), 1)
        out = self.path("kld.json")
        code = vj_main(["kld", "--ref", ref, "--cand", cand, "--threshold", "0.001", "--json-out", out])
        self.assertEqual(code, 1)
        with open(out, encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertFalse(report["pass"])
        self.assertGreater(report["mean_kld"], 0.0)
        self.assertLessEqual(report["ci95_mean"][0], report["mean_kld"])
        self.assertGreaterEqual(report["ci95_mean"][1], report["mean_kld"])

    def test_threshold_pass(self):
        ref = self.write("ref.json", [_record("p0", {"a": 0.9, "b": 0.1})])
        self.assertEqual(run_kld(ref, ref, iterations=10, threshold=0.0)["pass"], True)


class ItemTest(unittest.TestCase):
    def test_builtin_shape(self):
        items = build_items()
        self.assertGreaterEqual(len(items), 100)
        self.assertEqual(set(item.task for item in items), set(TASKS))
        for item in items:
            self.assertTrue(item.prompt)
            self.assertTrue(item.id)

    def test_screen_is_stratified_and_deterministic(self):
        first = select_items(screen=100)
        second = select_items(screen=100)
        self.assertEqual(100, len(first))
        self.assertEqual([i.id for i in first], [i.id for i in second])
        self.assertEqual(set(TASKS), set(i.task for i in first))
        self.assertEqual(10, len(select_items(screen=10)))

    def test_graders(self):
        items = {item.task: item for item in build_items()}
        self.assertTrue(grade(items["arithmetic"], str(items["arithmetic"].answer)))
        self.assertFalse(grade(items["arithmetic"], "nope"))
        self.assertTrue(grade(items["multiple_choice"], items["multiple_choice"].answer + ")"))
        self.assertEqual(
            grade(items["code_completion"], '"' + str(items["code_completion"].answer) + '"'),
            True,
        )
        self.assertTrue(grade(items["instruction_following"], items["instruction_following"].answer.upper()))
        self.assertTrue(grade(items["long_context_retrieval"], "```" + items["long_context_retrieval"].answer + "```"))
        tool = items["tool_call_json"]
        self.assertTrue(grade(tool, "```json\n" + json.dumps(tool.answer) + "\n```"))
        self.assertFalse(grade(tool, json.dumps({"name": tool.answer["name"], "arguments": {}})))

    def test_wilson_interval(self):
        low, high = wilson_interval(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertEqual([0.0, 0.0], wilson_interval(0, 0))


class SuiteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.items = build_items()

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def run_suite(self, server, extra):
        out = self.path("report-%d.json" % len(os.listdir(self.tmp.name)))
        code = vj_main(["suite", "--base-url", server.base_url, "--json-out", out] + extra)
        with open(out, encoding="utf-8") as handle:
            return code, json.load(handle)

    def test_screen_100_scores_perfectly_with_solver(self):
        with MockV1Server(perfect_responder(self.items)) as server:
            code, report = self.run_suite(server, ["--screen", "100"])
        self.assertEqual(code, 0)
        self.assertEqual(report["items"], 100)
        self.assertEqual(report["mode"], "screen")
        self.assertEqual(set(report["tasks"]), set(TASKS))
        self.assertEqual(report["overall"]["passed"], 100)
        self.assertAlmostEqual(report["overall"]["score"], 1.0)
        self.assertEqual(report["decoding"]["temperature"], 0.0)
        self.assertLessEqual(report["overall"]["ci95"][0], 1.0)
        self.assertGreaterEqual(report["overall"]["ci95"][1], 1.0)
        self.assertIn("vj-eval report", markdown_report(report))

    def test_reruns_are_identical(self):
        with MockV1Server(perfect_responder(self.items)) as server:
            _, first = self.run_suite(server, ["--screen", "12"])
            _, second = self.run_suite(server, ["--screen", "12"])
        self.assertEqual(first["results"], second["results"])
        self.assertEqual(first["tasks"], second["tasks"])

    def test_task_filter_and_full_mode(self):
        with MockV1Server(perfect_responder(self.items)) as server:
            code, report = self.run_suite(server, ["--tasks", "arithmetic"])
        self.assertEqual(code, 0)
        self.assertEqual(report["mode"], "full")
        self.assertEqual(set(report["tasks"]), {"arithmetic"})
        self.assertEqual(report["items"], 30)

    def test_requests_are_deterministic(self):
        with MockV1Server(perfect_responder(self.items)) as server:
            self.run_suite(server, ["--screen", "6"])
            requests = list(server.requests)
        self.assertEqual(len(requests), 6)
        for _, payload in requests:
            self.assertEqual(payload["temperature"], 0.0)
            self.assertEqual(payload["seed"], 0)
            self.assertNotIn("stream", payload)

    def test_concurrency_matches_sequential(self):
        with MockV1Server(perfect_responder(self.items)) as server:
            _, sequential = self.run_suite(server, ["--screen", "12", "--concurrency", "1"])
            _, parallel = self.run_suite(server, ["--screen", "12", "--concurrency", "4"])
        self.assertEqual(sequential["results"], parallel["results"])


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.items = build_items()

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_compare_pass_and_fail_cli(self):
        with MockV1Server(perfect_responder(self.items)) as server:
            base_path = self.path("base.json")
            code = vj_main(["suite", "--base-url", server.base_url, "--screen", "12", "--json-out", base_path])
            self.assertEqual(code, 0)
        with open(base_path, encoding="utf-8") as handle:
            base = json.load(handle)

        same = copy.deepcopy(base)
        same_path = self.path("same.json")
        with open(same_path, "w", encoding="utf-8") as handle:
            json.dump(same, handle)
        self.assertEqual(vj_main(["compare", "--baseline", base_path, "--candidate", same_path]), 0)

        worse = copy.deepcopy(base)
        worse["overall"]["score"] -= 0.05
        worse["tasks"]["arithmetic"]["score"] -= 0.05
        worse_path = self.path("worse.json")
        with open(worse_path, "w", encoding="utf-8") as handle:
            json.dump(worse, handle)
        self.assertEqual(vj_main(["compare", "--baseline", base_path, "--candidate", worse_path]), 1)
        report = compare_reports(base, worse)
        self.assertFalse(report["pass"])
        self.assertAlmostEqual(report["delta"], -0.05, places=9)

    def test_relative_floor(self):
        base = {"overall": {"score": 0.50}, "tasks": {}}
        candidate = {"overall": {"score": 0.48}, "tasks": {}}
        self.assertFalse(compare_reports(base, candidate, max_drop=1.0, min_relative=0.98)["pass"])
        self.assertTrue(compare_reports(base, candidate, max_drop=1.0, min_relative=0.95)["pass"])

    def test_per_task_gate(self):
        base = {"overall": {"score": 0.90}, "tasks": {"arithmetic": {"score": 0.90}}}
        candidate = {"overall": {"score": 0.895}, "tasks": {"arithmetic": {"score": 0.80}}}
        self.assertFalse(compare_reports(base, candidate)["pass"])

    def test_bad_path_returns_error_code(self):
        self.assertEqual(vj_main(["compare", "--baseline", self.path("nope.json"), "--candidate", self.path("no.json")]), 2)


if __name__ == "__main__":
    unittest.main()
