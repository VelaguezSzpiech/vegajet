# SPDX-License-Identifier: AGPL-3.0-only
"""tools/universal_bench_report.py: the scorecard for a universal-engine run.

A small inline telemetry CSV (the rig logger's 100 ms header, one cell deliberately empty and one run of two
throttled samples) and an inline block of 'vegajet run --universal --sweep' stderr are scored end to end: the
numbers are checked against values worked out by hand, not against the tool's own output, and the CLI is run as a
subprocess so the reported file/exit-code contract is covered too.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.dont_write_bytecode = True
REPORT = load_tool("universal_bench_report")

HEADER = "t_ms,sclk,mclk,socclk,vddgfx_mv,power_w,edge_c,junction_c,hbm_c,busy,throttle"

# 6 samples at 100 ms. Peak sclk 1704 (all samples hold it), mclk pinned at 1000, HBM peaks at exactly the 75 C
# soft ceiling on the last sample, power peaks at 250 W with the last cell empty, and samples 2-3 are throttled.
CSV_COOL = "\n".join([
    HEADER,
    "0,1700,1000,1200,850,180.0,60,70,68,99,0",
    "100,1702,1000,1200,850,200.0,61,71,70,99,0",
    "200,1704,1000,1200,860,250.0,62,72,73,100,1",
    "300,1698,1000,1200,860,240.0,63,73,74,100,1",
    "400,1700,1000,1200,855,190.0,62,72,72,98,0",
    "500,1700,1000,1200,850,,63,73,75,99,0",
]) + "\n"

# One sample drops out of the top clock step: 3 of 4 samples hold within 0.97 of the 1700 MHz peak.
CSV_DROOP = "\n".join([
    HEADER,
    "0,1700,1000,1200,850,150.0,60,70,61,90,0",
    "100,1700,1000,1200,850,150.0,60,70,61,90,0",
    "200,1400,1000,1200,850,150.0,60,70,61,90,0",
    "300,1700,1000,1200,850,150.0,60,70,61,90,0",
]) + "\n"

# Past the 80 C hard kill: the report has to say so instead of averaging it away.
CSV_HOT = "\n".join([
    HEADER,
    "0,1700,1000,1200,900,260.0,70,80,78,100,0",
    "100,1700,1000,1200,900,260.0,70,81,82,100,0",
]) + "\n"

SWEEP = "\n".join([
    "[vegajet] sweep: load + upload 812.5 ms (once)",
    "[vegajet] sweep run 0: 4 prompt + 8 generated, wall 240.0 ms (prefill 12.0, decode 228.0, 28.50 ms/token),"
    " tokens == run 0",
    "[vegajet] sweep run 1: 4 prompt + 8 generated, wall 230.0 ms (prefill 11.0, decode 219.0, 27.38 ms/token),"
    " tokens == run 0",
    "[vegajet] sweep run 2: 4 prompt + 8 generated, wall 235.0 ms (prefill 11.5, decode 223.5, 27.94 ms/token),"
    " tokens != run 0",
    "[vegajet] sweep: 2/3 runs token-identical to run 0",
]) + "\n"

SWEEP_FAILED = "\n".join([
    "[vegajet] sweep: load + upload 812.5 ms (once)",
    "[vegajet] sweep run 0: kernel status 2 (AllReduce timeout)",
    "[vegajet] sweep run 1: 4 prompt + 8 generated, wall 230.0 ms (prefill 11.0, decode 219.0, 27.38 ms/token),"
    " tokens != run 0",
]) + "\n"


class TelemetryParsing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cool = REPORT.parse_telemetry_csv(CSV_COOL, "cool.csv")
        cls.droop = REPORT.parse_telemetry_csv(CSV_DROOP, "droop.csv")
        cls.hot = REPORT.parse_telemetry_csv(CSV_HOT, "hot.csv")

    def test_columns_and_sample_count(self):
        self.assertEqual(self.cool.columns, HEADER.split(","))
        self.assertEqual(len(self.cool.samples), 6)
        self.assertEqual(self.cool.samples[0]["t_ms"], 0.0)

    def test_interval_from_t_ms_deltas(self):
        self.assertEqual(self.cool.interval_ms(), 100)
        self.assertEqual(self.cool.duration_ms(), 500)

    def test_empty_cell_is_no_sample(self):
        power = self.cool.values("power_w")
        self.assertEqual(len(power), 5)  # the empty cell on the last sample is not a 0 W reading
        self.assertEqual(power[-1], 190.0)

    def test_thermals_and_power(self):
        summary = REPORT.telemetry_summary(self.cool)
        self.assertEqual(summary["hbm_c"]["max"], 75.0)
        self.assertEqual(summary["hbm_c"]["min"], 68.0)
        self.assertEqual(summary["first_hbm_soft_c_ms"], 500)
        self.assertIsNone(summary["first_hbm_hard_c_ms"])
        self.assertEqual(summary["power_w"]["max"], 250.0)
        self.assertAlmostEqual(summary["power_w"]["mean"], 212.0)
        self.assertEqual(summary["junction_c"]["max"], 73.0)

    def test_clock_hold(self):
        cool = REPORT.telemetry_summary(self.cool)
        self.assertEqual(cool["sclk"]["peak"], 1704.0)
        self.assertAlmostEqual(cool["sclk"]["threshold"], 1704.0 * 0.97)
        self.assertAlmostEqual(cool["sclk"]["hold_pct"], 100.0)  # 1698 is still inside 3 % of 1704
        self.assertAlmostEqual(cool["mclk"]["hold_pct"], 100.0)
        droop = REPORT.telemetry_summary(self.droop)
        self.assertAlmostEqual(droop["sclk"]["hold_pct"], 75.0)  # 3 of 4 samples at the top step
        self.assertEqual(droop["sclk"]["held_samples"], 3)
        loose = REPORT.telemetry_summary(self.droop, hold_frac=0.80)
        self.assertAlmostEqual(loose["sclk"]["hold_pct"], 100.0)  # 1400 is within 20 % of 1700

    def test_throttle_runs_and_duration(self):
        throttle = REPORT.telemetry_summary(self.cool)["throttle"]
        self.assertEqual(throttle["count"], 2)
        self.assertEqual(throttle["max_value"], 1.0)
        self.assertAlmostEqual(throttle["pct"], 100.0 * 2 / 6)
        self.assertEqual(throttle["longest_run"], 2)
        self.assertAlmostEqual(throttle["longest_ms"], 200.0)
        self.assertAlmostEqual(throttle["total_ms"], 200.0)

    def test_no_header_uses_documented_order(self):
        text = "\n".join([line for line in CSV_COOL.strip().splitlines()[1:]]) + "\n"
        tel = REPORT.parse_telemetry_csv(text, "headerless.csv")
        self.assertEqual(len(tel.samples), 6)
        self.assertEqual(tel.samples[2]["sclk"], 1704.0)
        self.assertEqual(tel.samples[2]["throttle"], 1.0)

    def test_empty_input_is_an_error(self):
        with self.assertRaises(ValueError):
            REPORT.parse_telemetry_csv("# nothing here\n", "empty.csv")


class SweepParsing(unittest.TestCase):
    def test_runs_and_identity(self):
        sweep = REPORT.parse_sweep_stderr(SWEEP)
        self.assertAlmostEqual(sweep["load_ms"], 812.5)
        self.assertEqual(len(sweep["runs"]), 3)
        self.assertEqual(sweep["runs"][0]["prompt_tokens"], 4)
        self.assertEqual(sweep["runs"][0]["generated"], 8)
        self.assertAlmostEqual(sweep["runs"][0]["wall_ms"], 240.0)
        self.assertAlmostEqual(sweep["runs"][0]["prefill_ms"], 12.0)
        self.assertAlmostEqual(sweep["runs"][0]["decode_ms"], 228.0)
        self.assertAlmostEqual(sweep["runs"][0]["ms_per_token"], 28.50)
        self.assertEqual([r["identical_to_run0"] for r in sweep["runs"]], [True, True, False])
        self.assertEqual((sweep["identical"], sweep["total"]), (2, 3))
        self.assertFalse(sweep["all_identical"])
        self.assertEqual(sweep["errors"], [])
        # 8 tokens in 228.0 / 219.0 / 223.5 ms of decode
        self.assertAlmostEqual(sweep["decode_tok_per_s"]["max"], 8 * 1000.0 / 219.0, places=6)
        self.assertEqual(sweep["decode_tok_per_s"]["n"], 3)

    def test_error_run_is_reported(self):
        sweep = REPORT.parse_sweep_stderr(SWEEP_FAILED)
        self.assertEqual(sweep["errors"], ["kernel status 2 (AllReduce timeout)"])
        self.assertFalse(sweep["all_identical"])
        self.assertEqual(len(sweep["runs"]), 2)

    def test_unrelated_stderr_is_ignored(self):
        sweep = REPORT.parse_sweep_stderr("[vegajet] universal: no engine attached\n")
        self.assertEqual(sweep["runs"], [])
        self.assertIsNone(sweep["identical"])


class Scorecard(unittest.TestCase):
    def setUp(self):
        self.cool = REPORT.parse_telemetry_csv(CSV_COOL, "cool.csv")
        self.hot = REPORT.parse_telemetry_csv(CSV_HOT, "hot.csv")

    def test_headline_takes_the_worst_of_every_series(self):
        card = REPORT.build_scorecard([self.cool, self.hot])
        self.assertEqual(card["schema"], "vegajet.universal_bench.v1")
        self.assertEqual(len(card["series"]), 2)
        self.assertEqual(card["headline"]["max_hbm_c"], 82.0)
        self.assertEqual(card["headline"]["max_power_w"], 260.0)
        self.assertEqual(card["headline"]["throttle_count"], 2)
        self.assertEqual(card["headline"]["samples"], 8)

    def test_soft_ceiling_warns_and_hard_ceiling_fails(self):
        soft = REPORT.build_scorecard([self.cool])
        self.assertEqual(soft["verdict"]["status"], "warn")  # 75 C is the soft ceiling, reached exactly
        hbm = [c for c in soft["verdict"]["checks"] if c["check"] == "hbm_c"][0]
        self.assertEqual(hbm["status"], "warn")
        hard = REPORT.build_scorecard([self.hot])
        self.assertEqual(hard["verdict"]["status"], "fail")
        self.assertEqual([c for c in hard["verdict"]["checks"] if c["check"] == "hbm_c"][0]["status"], "fail")

    def test_sweep_identity_feeds_the_verdict(self):
        sweep = REPORT.parse_sweep_stderr(SWEEP)
        card = REPORT.build_scorecard([self.cool], sweep)
        checks = {c["check"]: c for c in card["verdict"]["checks"]}
        self.assertEqual(checks["sweep"]["status"], "warn")  # 2/3 identical, not a clean sweep
        clean = SWEEP.replace("2/3 runs", "3/3 runs").replace("tokens != run 0", "tokens == run 0")
        clean_card = REPORT.build_scorecard([self.cool], REPORT.parse_sweep_stderr(clean))
        self.assertEqual([c for c in clean_card["verdict"]["checks"] if c["check"] == "sweep"][0]["status"], "ok")
        broken = REPORT.build_scorecard([self.cool], REPORT.parse_sweep_stderr(SWEEP_FAILED))
        self.assertEqual(broken["verdict"]["status"], "fail")  # a failed run is a fail, not a warning

    def test_markdown_names_every_headline(self):
        card = REPORT.build_scorecard([self.cool], REPORT.parse_sweep_stderr(SWEEP))
        text = REPORT.render_markdown(card)
        self.assertIn("# Universal engine scorecard", text)
        self.assertIn("| max HBM | 75.0 C |", text)
        self.assertIn("| max power | 250.0 W |", text)
        self.assertIn("| sclk hold | 100.0 % |", text)
        self.assertIn("| throttle samples | 2 |", text)
        self.assertIn("Verdict: **warn**", text)
        self.assertIn("| 0 | 4 | 8 | 240.0 ms | 228.0 ms | 28.50 | 35.1 | == run 0 |", text)
        self.assertIn("| 2 | 4 | 8 | 235.0 ms | 223.5 ms | 27.94 | 35.8 | != run 0 |", text)
        self.assertIn("load + upload: 812.5 ms (once)", text)

    def test_cli_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "cool.csv").write_text(CSV_COOL)
            (base / "sweep.err").write_text(SWEEP)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools/universal_bench_report.py"), str(base / "cool.csv"),
                 "--sweep-log", str(base / "sweep.err"), "--json-out", str(base / "card.json"),
                 "--markdown-out", str(base / "card.md")],
                capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            card = json.loads((base / "card.json").read_text())
            self.assertEqual(card["schema"], "vegajet.universal_bench.v1")
            self.assertEqual(card["headline"]["max_hbm_c"], 75.0)
            self.assertEqual(card["sweep"]["total"], 3)
            self.assertIn("Verdict: **warn**", (base / "card.md").read_text())

    def test_cli_exits_nonzero_on_a_hard_ceiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "hot.csv").write_text(CSV_HOT)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools/universal_bench_report.py"), str(base / "hot.csv"),
                 "--json-out", str(base / "hot.json")],
                capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            card = json.loads((base / "hot.json").read_text())
            self.assertEqual(card["verdict"]["status"], "fail")


if __name__ == "__main__":
    unittest.main()
