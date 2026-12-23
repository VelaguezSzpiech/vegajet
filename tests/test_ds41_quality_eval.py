# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/ds41_quality_eval.py (CPU/offline only, no GPU)."""
import contextlib
import importlib.util
import io
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True


def load_tool():
    spec = importlib.util.spec_from_file_location("ds41_quality_eval", ROOT / "tools" / "ds41_quality_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QE = load_tool()

COHERENT = {
    "systems_prose": (
        "Tensor parallelism splits each layer's weight matrix across the GPUs.\n"
        "Each GPU computes a partial matrix product on its local slice.\n"
        "An AllReduce sums the partial results so every rank has the full output."
    ),
    "cpp20_binary_search": (
        "#include <optional>\n"
        "#include <vector>\n\n"
        "std::optional<size_t> binary_search(const std::vector<int>& values, int target) {\n"
        "    size_t lo = 0, hi = values.size();\n"
        "    while (lo < hi) {\n"
        "        size_t mid = lo + (hi - lo) / 2;\n"
        "        if (values[mid] < target) lo = mid + 1;\n"
        "        else hi = mid;\n"
        "    }\n"
        "    if (lo < values.size() && values[lo] == target) return lo;\n"
        "    return std::nullopt;\n"
        "}\n\n"
        "assert(binary_search({1, 3, 5}, 3) == std::optional<size_t>(1));\n"
        "assert(!binary_search({2, 4}, 7).has_value());"
    ),
    "python_dp": (
        "def min_coins(coins, amount):\n"
        "    dp = [float('inf')] * (amount + 1)\n"
        "    dp[0] = 0\n"
        "    for coin in coins:\n"
        "        for value in range(coin, amount + 1):\n"
        "            dp[value] = min(dp[value], dp[value - coin] + 1)\n"
        "    return dp[amount]\n\n"
        "print(min_coins([1, 2, 5], 11))"
    ),
    "math_word": (
        "First leg: 60 km/h times 2.5 hours = 150 km.\n"
        "Second leg: 80 km/h times 1.5 hours = 120 km.\n"
        "Total distance = 150 + 120 = 270 km."
    ),
    "json_tool_call": '{"name": "get_weather", "arguments": {"city": "Paris", "units": "celsius"}}',
    "factual_reasoning": (
        "2^10 equals 1024, which is larger than 10^3 = 1000; "
        "the exact positive difference is 24."
    ),
}

FILENAMES = {
    "systems_prose": "1_systems_prose.log",
    "cpp20_binary_search": "2_cpp20_binary_search.log",
    "python_dp": "3_python_dp.log",
    "math_word": "4_math_word.log",
    "json_tool_call": "5_json_tool_call.log",
    "factual_reasoning": "6_factual_reasoning.log",
}


def make_bench_log(text, tps=45.0, n_gen=48):
    payload = len(text.encode("utf-8"))
    stderr = (
        "[vegajet] pack run 0: 14 prompt + %d generated, wall 1300.0 ms "
        "(prefill 300.0, decode 1000.0, %.2f tok/s), %d bytes\n"
        % (n_gen, tps, payload)
    )
    stdout = (
        "ds41 pack: synthetic fixture\n"
        "  dry-run: PASS (no device was opened)\n"
        "[vegajet::kfd] AllReduce: PEER_BAR_P2P PUSH-ONLY DUAL-BAR (payload @ 0x26e4000000)\n"
        "%s\n" % text
    )
    return stderr + stdout


def write_log(directory, prompt_id, text, tps=45.0):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / FILENAMES[prompt_id]
    path.write_text(make_bench_log(text, tps=tps), encoding="utf-8")
    return path


class QualityEvalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.cand = self.root / "cand"

    def run_eval(self, extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = QE.main(list(extra))
        return rc, out.getvalue()

    def write_coherent_pair(self, base_tps=40.0, cand_tps=50.0):
        for prompt in QE.PROMPTS:
            text = COHERENT[prompt["id"]]
            write_log(self.base, prompt["id"], text, tps=base_tps)
            write_log(self.cand, prompt["id"], text, tps=cand_tps)

    def test_builtin_suite_has_six_multi_domain_prompts(self):
        self.assertEqual(len(QE.PROMPTS), 6)
        ids = [p["id"] for p in QE.PROMPTS]
        self.assertEqual(ids, [
            "systems_prose", "cpp20_binary_search", "python_dp",
            "math_word", "json_tool_call", "factual_reasoning",
        ])
        domains = {p["domain"] for p in QE.PROMPTS}
        self.assertEqual(domains, {"prose", "cpp", "python", "math", "json", "factual"})
        self.assertEqual(len(QE.select_prompts("all")), 6)
        self.assertEqual([p["id"] for p in QE.select_prompts("1,5")],
                         ["systems_prose", "json_tool_call"])
        self.assertEqual([p["index"] for p in QE.select_prompts("p2,python")], [2, 3])

    def test_coherent_baseline_identical_passes_all_six(self):
        self.write_coherent_pair()
        json_out = self.root / "report.json"
        rc, out = self.run_eval([
            "--prompts", "all",
            "--baseline-dir", str(self.base),
            "--candidate-dir", str(self.cand),
            "--json-out", str(json_out),
        ])
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS (>= 95.0%, <= 5% budget)", out)
        self.assertNotIn("Skipped prompts", out)
        report = json.loads(json_out.read_text(encoding="utf-8"))
        agg = report["aggregate"]
        self.assertEqual(agg["prompts_evaluated"], 6)
        self.assertAlmostEqual(agg["mean_retention_pct"], 100.0, places=6)
        self.assertEqual(agg["repetition_failures"], 0)
        self.assertEqual(agg["structural_pass"], 6)
        self.assertTrue(agg["passed"])
        for row in report["prompts"]:
            self.assertTrue(row["passed"], row)
            self.assertTrue(row["baseline_structural_ok"], row)
            self.assertTrue(row["candidate_structural_ok"], row)
            self.assertAlmostEqual(row["prefix_ratio"], 1.0, places=6)
            self.assertAlmostEqual(row["edit_similarity"], 1.0, places=6)

    def test_minor_wording_variance_over_95_passes(self):
        base_text = COHERENT["systems_prose"]
        cand_text = base_text.replace("sums", "combines")
        write_log(self.base, "systems_prose", base_text, tps=46.0)
        write_log(self.cand, "systems_prose", cand_text, tps=50.0)
        json_out = self.root / "variance.json"
        rc, out = self.run_eval([
            "--prompts", "1",
            "--baseline-dir", str(self.base),
            "--candidate-dir", str(self.cand),
            "--json-out", str(json_out),
        ])
        self.assertEqual(rc, 0, out)
        report = json.loads(json_out.read_text(encoding="utf-8"))
        row = report["prompts"][0]
        self.assertGreater(row["retention_pct"], 95.0)
        self.assertLess(row["prefix_ratio"], 1.0)  # divergence in the middle
        self.assertLess(row["edit_distance"], row["cand_tokens"])
        self.assertTrue(row["passed"])
        self.assertIn("PASS (>= 95.0%, <= 5% budget)", out)

    def test_repetition_loop_is_immediate_fail(self):
        write_log(self.base, "systems_prose", COHERENT["systems_prose"], tps=46.0)
        looped = (
            "Tensor parallelism requires an AllReduce because each GPU computes a partial result. "
            + "Do not include any other information. " * 5
        )
        write_log(self.cand, "systems_prose", looped, tps=60.0)
        json_out = self.root / "loop.json"
        rc, out = self.run_eval([
            "--prompts", "systems_prose",
            "--baseline-dir", str(self.base),
            "--candidate-dir", str(self.cand),
            "--json-out", str(json_out),
        ])
        self.assertEqual(rc, 1, out)
        report = json.loads(json_out.read_text(encoding="utf-8"))
        row = report["prompts"][0]
        self.assertTrue(row["candidate_repetition"]["loop"])
        self.assertIn("do not include any other information", row["candidate_repetition"]["phrase"])
        self.assertGreaterEqual(row["candidate_repetition"]["count"], 3)
        self.assertEqual(row["retention_pct"], 0.0)
        self.assertFalse(row["passed"])
        self.assertIn("FAIL", out)
        self.assertFalse(report["aggregate"]["passed"])
        self.assertIn("candidate repetition", " ".join(report["aggregate"]["hard_fail_reasons"]))

    def test_broken_json_fails_structural_check(self):
        write_log(self.base, "json_tool_call", COHERENT["json_tool_call"], tps=45.0)
        broken = '{"name": "get_weather", "arguments": {"city": "Paris"'
        write_log(self.cand, "json_tool_call", broken, tps=50.0)
        json_out = self.root / "broken_json.json"
        rc, out = self.run_eval([
            "--prompts", "json",
            "--baseline-dir", str(self.base),
            "--candidate-dir", str(self.cand),
            "--json-out", str(json_out),
        ])
        self.assertEqual(rc, 1, out)
        report = json.loads(json_out.read_text(encoding="utf-8"))
        row = report["prompts"][0]
        self.assertTrue(row["baseline_structural_ok"])
        self.assertFalse(row["candidate_structural_ok"])
        self.assertIn("invalid JSON", row["candidate_structural_detail"])
        self.assertEqual(row["retention_pct"], 0.0)
        self.assertFalse(row["passed"])
        self.assertIn("FAIL", out)

    def test_garbage_output_fails_structural_check(self):
        write_log(self.base, "systems_prose", COHERENT["systems_prose"], tps=45.0)
        write_log(self.cand, "systems_prose", "!!! ### 123 @@@ ??? *** /// %%%", tps=55.0)
        rc, out = self.run_eval([
            "--prompts", "1",
            "--baseline-dir", str(self.base),
            "--candidate-dir", str(self.cand),
        ])
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL", out)
        self.assertIn("candidate structural check failed", out)

    def test_speed_vs_quality_markdown_table_formatting(self):
        write_log(self.base, "systems_prose", COHERENT["systems_prose"], tps=40.0)
        write_log(self.cand, "systems_prose", COHERENT["systems_prose"], tps=50.0)
        rc, out = self.run_eval([
            "--prompts", "1",
            "--baseline-dir", str(self.base),
            "--candidate-dir", str(self.cand),
        ])
        self.assertEqual(rc, 0, out)
        self.assertIn(
            "| # | Prompt | Prefix | EditSim | Repetition | Structural | Retention | "
            "Base tok/s | Cand tok/s | Speedup | Verdict |",
            out,
        )
        row = next(line for line in out.splitlines() if line.startswith("| 1 | Systems prose"))
        self.assertIn("40.00", row)
        self.assertIn("50.00", row)
        self.assertIn("1.25x", row)
        self.assertIn("100.0%", row)
        self.assertIn("PASS", row)
        self.assertIn("### Speed vs Quality", out)
        self.assertIn("| Mean decode tok/s | 40.00 | 50.00 | +25.00% |", out)
        self.assertIn("| **Verdict** | | | **PASS (>= 95.0%, <= 5% budget)** |", out)
        self.assertIn("**Verdict: PASS (>= 95.0%, <= 5% budget)**", out)

    def test_live_run_cmd_mode(self):
        write_log(self.base, "systems_prose", COHERENT["systems_prose"], tps=45.0)
        fixture = self.root / "fixture.json"
        fixture.write_text(json.dumps({"systems_prose": COHERENT["systems_prose"]}), encoding="utf-8")
        helper = self.root / "fake_engine.py"
        helper.write_text(
            "import json, sys\n"
            "data = json.load(open(sys.argv[1], encoding='utf-8'))\n"
            "text = data[sys.argv[2]]\n"
            "print('[vegajet::kfd] AllReduce: PEER_BAR_P2P synthetic')\n"
            "print(text)\n"
            "print('[vegajet] pack run 0: 14 prompt + 48 generated, wall 1000.0 ms "
            "(prefill 200.0, decode 800.0, 60.00 tok/s), %d bytes' % len(text), file=sys.stderr)\n",
            encoding="utf-8",
        )
        out_dir = self.root / "live-runs"
        cmd = "%s %s %s {prompt_id}" % (
            shlex.quote(sys.executable), shlex.quote(str(helper)), shlex.quote(str(fixture))
        )
        json_out = self.root / "live.json"
        rc, out = self.run_eval([
            "--prompts", "1",
            "--baseline-dir", str(self.base),
            "--run-cmd", cmd,
            "--out-dir", str(out_dir),
            "--json-out", str(json_out),
        ])
        self.assertEqual(rc, 0, out)
        self.assertTrue((out_dir / "candidate" / "1_systems_prose.log").is_file())
        report = json.loads(json_out.read_text(encoding="utf-8"))
        row = report["prompts"][0]
        self.assertAlmostEqual(row["candidate_tok_s"], 60.0)
        self.assertAlmostEqual(row["baseline_tok_s"], 45.0)
        self.assertAlmostEqual(row["retention_pct"], 100.0, places=6)
        self.assertIn("PASS (>= 95.0%, <= 5% budget)", out)

    def test_log_extraction_handles_allreduce_tail_and_no_output_errors(self):
        path = self.root / "saved.log"
        path.write_text(make_bench_log(COHERENT["math_word"], tps=42.5), encoding="utf-8")
        parsed = QE.parse_bench_log(path)
        self.assertEqual(parsed["text"], COHERENT["math_word"])
        self.assertAlmostEqual(parsed["tok_s"], 42.5)
        err = self.root / "error.log"
        err.write_text(
            "ds41 pack: synthetic\n  dry-run: FAIL (no device was opened)\n",
            encoding="utf-8",
        )
        parsed_err = QE.parse_bench_log(err)
        self.assertEqual(parsed_err["text"], "")
        self.assertIsNone(parsed_err["tok_s"])


if __name__ == "__main__":
    unittest.main()
