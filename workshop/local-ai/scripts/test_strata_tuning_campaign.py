"""Unit tests for the Strata tuning campaign: pure config mutation, arm order, id/hash safety,
classification, ownership/reap/recorder gates and the GPU-energy trapezoid. No GPU, server, unit,
container or subprocess is touched: everything under test is pure. Run:
  python3 -m unittest test_strata_tuning_campaign -v   (from $HOME/local-ai/scripts)
"""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import strata_tuning_campaign as c

PROD = {
    "exe": "$HOME/local-ai/scripts/strata-docker-wrapper.sh",
    "backend": "hip",
    "args": ["--pack", "/pack", "--prefill", "4096", "--max-context", "262208", "--kv", "int8",
             "--pool-workers", "15", "--adapt-every", "0", "--lookup-max-t", "4"],
    "cwd": "$HOME/src/strata-0.2.12",
    "tokenizer": "/tokenizer",
    "model_name": "flash-next-coder",
    "log": "$HOME/local-ai/results/strata-flash-next-coder.log",
    "host": "127.0.0.1",
    "port": 8080,
    "env": {"STRATA_WATCHDOG_S": "60"},
    "reasoning_effort": "none",
}

NOW = dt.datetime(2026, 11, 11, 22, 0, 0, tzinfo=dt.timezone.utc)


def base_verdict(**over):
    v = {
        "outcome": "pass", "quality_pass": True, "reason": None,
        "telemetry_health": {"samples": 62, "fail_reason": None, "pin_max_s": 0,
                             "edge_max": 52.0, "junction_max": 69.0, "hbm_max": 55.0,
                             "vrgfx_max": 48, "vrsoc_max": 45, "vrmem_max": 38,
                             "rpm_min": 1646, "rpm_max": 2368},
        "status": {"context": {"native": 262208, "max_positions": 262208}},
        "perf": [{"ttft_s": 13.2, "wall_s": 16.9,
                  "log_timings": {"prompt": "6526", "prefill": 495.2, "generated": "256", "decode": 69.3},
                  "usage": {"prompt_tokens": 6526, "completion_tokens": 256}},
                 {"ttft_s": 14.6, "wall_s": 18.2,
                  "log_timings": {"prefill": 496.6, "decode": 69.7},
                  "usage": {"prompt_tokens": 7207, "completion_tokens": 256}}],
    }
    v.update(over)
    return v


class OrderTest(unittest.TestCase):
    def test_workers_default_order(self):
        arms = c.worker_arms(150)
        self.assertEqual([a["label"] for a in arms], ["w15", "w11", "w11-2", "w15-2", "w8", "w12"])
        self.assertEqual([a["knob"]["value"] for a in arms], ["15", "11", "11", "15", "8", "12"])
        for a in arms:
            self.assertEqual(a["knob"]["arg"], "--pool-workers")
            self.assertEqual(a["pairs_with"], "w15")

    def test_workers_repeat_appends_pair(self):
        arms = c.worker_arms(150, repeat=True)
        self.assertEqual([a["label"] for a in arms],
                         ["w15", "w11", "w11-2", "w15-2", "w8", "w12", "w15-3", "w11-3"])

    def test_options_matrix_labels(self):
        self.assertEqual([a["label"] for a in c.option_arms(150)],
                         ["baseline", "adapt4", "swizzle", "swizzle-reduce12", "gr-split", "cpu-share-auto",
                          "kv-q4-0", "kv-resident-32768", "lookup-chain2", "lookup-max6", "prefill8192",
                          "batch2-mtp", "streamkv-batch2"])

    def test_one_knob_or_explicit_dependency_per_arm(self):
        for a in c.option_arms(150):
            if a["label"] == "baseline":
                self.assertIsNone(a["knob"])
                continue
            self.assertIsNotNone(a["knob"], a["label"])
            # composite arms declare every extra mutation as an explicit dependency
            if a["knob"] and "config" in a["knob"]:
                self.assertTrue(any(m.get("arg") == "--batch-mtp" for m in a["requires"]), a["label"])

    def test_swizzle_reduce12_explicit_dependency(self):
        arm = next(a for a in c.option_arms(150) if a["label"] == "swizzle-reduce12")
        self.assertEqual(arm["pairs_with"], "swizzle")
        self.assertTrue(any(m.get("env") == "STRATA_GFX906_ATTN_QUERY_SWIZZLE" for m in arm["requires"]))

    def test_streamkv_batch2_pairs_with_streamed_kv_control(self):
        arm = next(a for a in c.option_arms(150) if a["label"] == "streamkv-batch2")
        self.assertEqual(arm["pairs_with"], "kv-resident-32768")
        self.assertTrue(any(m.get("arg") == "--kv-resident" for m in arm["requires"]))
        self.assertTrue(arm["batch"])


class ConfigMutationTest(unittest.TestCase):
    def test_baseline_only_isolates(self):
        arm = next(a for a in c.option_arms(150) if a["label"] == "baseline")
        cfg = c.build_trial_config(PROD, arm, Path("/tmp/runs/x"))
        self.assertEqual(cfg["args"], PROD["args"])
        self.assertEqual(cfg["port"], 18081)
        self.assertEqual(cfg["log"], "/tmp/runs/x/engine.log")
        self.assertEqual(cfg["env"]["STRATA_CONTAINER_NAME"], "strata-trial-203a98")
        self.assertEqual(cfg["env"]["STRATA_WATCHDOG_S"], "60")
        self.assertNotIn("parallel", cfg)

    def test_set_arg_replaces_in_place(self):
        args = c.set_arg(PROD["args"], "--pool-workers", "8")
        self.assertEqual(args[PROD["args"].index("--pool-workers") + 1], "8")
        self.assertEqual(PROD["args"][PROD["args"].index("--pool-workers") + 1], "15")  # input untouched
        self.assertEqual(len(args), len(PROD["args"]))

    def test_set_arg_appends_when_missing(self):
        args = c.set_arg(PROD["args"], "--kv-resident", "32768")
        self.assertEqual(args[-2:], ["--kv-resident", "32768"])
        self.assertNotIn("--kv-resident", PROD["args"])

    def test_batch_arm_parallel2_mtp_no_context_shrink(self):
        for label in ("batch2-mtp", "streamkv-batch2"):
            arm = next(a for a in c.option_arms(150) if a["label"] == label)
            cfg = c.build_trial_config(PROD, arm, Path("/tmp/runs/x"))
            self.assertEqual(cfg["parallel"], 2, label)
            self.assertIn("--batch-mtp", cfg["args"], label)
            # the context knob is untouched: no silent shrink
            self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "262208", label)

    def test_production_dict_and_file_never_mutated(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prod.json"
            p.write_text(json.dumps(PROD), encoding="utf-8")
            before = p.read_bytes()
            arm = next(a for a in c.option_arms(150) if a["label"] == "batch2-mtp")
            c.build_trial_config(json.loads(p.read_text()), arm, Path(td) / "run")
            self.assertEqual(p.read_bytes(), before)
        before_args = list(PROD["args"])
        c.build_trial_config(PROD, next(a for a in c.option_arms(150) if a["label"] == "adapt4"), Path("/tmp/r"))
        self.assertEqual(PROD["args"], before_args)
        self.assertEqual(PROD["env"], {"STRATA_WATCHDOG_S": "60"})


class HashTest(unittest.TestCase):
    def test_sha256_stable_and_content_sensitive(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f"
            p.write_bytes(b"abc")
            h1 = c.sha256(p)
            p.write_bytes(b"abc")
            self.assertEqual(h1, c.sha256(p))
            p.write_bytes(b"abd")
            self.assertNotEqual(h1, c.sha256(p))


class DependencyCheckTest(unittest.TestCase):
    def test_gr_split_requires_fast_default(self):
        self.assertTrue(c.gr_split_check(PROD)[0])
        bad = json.loads(json.dumps(PROD))
        bad["env"]["STRATA_GR_FAST"] = "0"
        ok, why = c.gr_split_check(bad)
        self.assertFalse(ok)
        self.assertIn("FAST", why)

    def test_swizzle_requires_int8(self):
        self.assertTrue(c.kv_int8_check(PROD)[0])
        bad = json.loads(json.dumps(PROD))
        bad["args"][bad["args"].index("--kv") + 1] = "fp16"
        self.assertFalse(c.kv_int8_check(bad)[0])


class ClassifyTest(unittest.TestCase):
    def test_smoke(self):
        self.assertEqual(c.classify(base_verdict(), {"label": "adapt4", "batch": False}, False)[0], "SMOKE")

    def test_candidate_quality_fail_rejects_and_continues(self):
        v = base_verdict(outcome="fail", quality_pass=False,
                         reason="correctness output did not match the required JSON exactly")
        name, _, stop = c.classify(v, {"label": "adapt4", "batch": False}, False)
        self.assertEqual(name, "REJECT")
        self.assertFalse(stop)

    def test_baseline_quality_fail_halts(self):
        v = base_verdict(outcome="fail", quality_pass=False, reason="incomplete or failed performance response")
        name, _, stop = c.classify(v, {"label": "baseline", "batch": False}, True)
        self.assertEqual(name, "REJECT")
        self.assertTrue(stop)

    def test_clock_collapse_inconclusive_stops(self):
        v = base_verdict(telemetry_health={"samples": 10, "fail_reason": "clock collapse (busy/clocks pinned)",
                                           "pin_max_s": 5})
        name, _, stop = c.classify(v, {"label": "adapt4", "batch": False}, False)
        self.assertEqual(name, "INCONCLUSIVE")
        self.assertTrue(stop)

    def test_telemetry_failure_stops(self):
        v = base_verdict(outcome="fail", quality_pass=None, telemetry_health={"samples": 0, "fail_reason": None})
        name, _, stop = c.classify(v, {"label": "adapt4", "batch": False}, False)
        self.assertEqual(name, "INCONCLUSIVE")
        self.assertTrue(stop)

    def test_cleanup_failure_stops(self):
        v = base_verdict(outcome="fail", quality_pass=None, reason="cleanup failed: docker: x")
        name, _, stop = c.classify(v, {"label": "adapt4", "batch": False}, False)
        self.assertEqual(name, "INCONCLUSIVE")
        self.assertTrue(stop)

    def test_batch_context_shrink_rejects(self):
        v = base_verdict(status={"context": {"native": 131072}})
        name, reason, stop = c.classify(v, {"label": "batch2-mtp", "batch": True}, False)
        self.assertEqual(name, "REJECT")
        self.assertIn("shrink", reason)
        self.assertFalse(stop)

    def test_aborted_stops(self):
        v = base_verdict(outcome="aborted", quality_pass=None)
        self.assertEqual(c.classify(v, {"label": "adapt4", "batch": False}, False)[0], "INCONCLUSIVE")


class MetricsTest(unittest.TestCase):
    def test_metrics_from_verdict(self):
        m = c.metrics_from_verdict(base_verdict())
        self.assertEqual(m["prefill_tps_mean"], 495.9)
        self.assertEqual(m["decode_tps_mean"], 69.5)
        self.assertEqual(m["ttft_s_mean"], 13.9)
        self.assertEqual(m["wall_s_total"], 35.1)
        self.assertEqual(m["prompt_tokens"], 13733)
        self.assertEqual(m["completion_tokens"], 512)
        self.assertEqual(m["quality_pass"], 1)
        self.assertEqual(m["junction_max"], 69.0)
        self.assertEqual(m["pin_max_s"], 0)


class EnergyTest(unittest.TestCase):
    def lines(self, samples):
        out = []
        for phase, ts, power in samples:
            sample = {"edge": 50, "junction": 55, "hbm": 48, "power": power, "sclk": 1400,
                      "mclk": 900, "busy": 60, "vrgfx": 45, "vrsoc": 46, "vrmem": 44, "rpm": 2600}
            out.append(json.dumps({"ts": ts, "phase": phase, "reason": None, "cap_w": 150.0,
                                   "hb_age_s": 1.0, "pin_s": 0, "sample": sample}))
        return "\n".join(out) + "\n"

    def test_trapezoid_gpu_only(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "telemetry.jsonl"
            p.write_text(self.lines([
                ("waiting-ready", 0.0, 20), ("perf-single", 1.0, 100),
                ("perf-single", 2.0, 100), ("perf-single", 3.0, 100),
                ("verdict", 4.0, 25)]), encoding="utf-8")
            e = c.perf_energy(p)
            self.assertEqual(e["energy_j_gpu"], 200.0)          # (100+100)/2 * 2s
            self.assertEqual(e["interval_s"], 2.0)
            self.assertEqual(e["n_samples"], 3)
            # energy only: no tokens/joule figure may be derived from the partial phase window
            self.assertNotIn("tokens", e)
            self.assertNotIn("tok_per_j_gpu", e)

    def test_gaps_split_integration(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "telemetry.jsonl"
            p.write_text(self.lines([
                ("perf-single", 0.0, 100), ("perf-single", 1.0, 100),
                ("perf-single", 9.0, 100), ("perf-single", 10.0, 100)]), encoding="utf-8")
            e = c.perf_energy(p)
            self.assertEqual(e["energy_j_gpu"], 200.0)          # two 1 s runs, gap not integrated
            self.assertEqual(e["interval_s"], 2.0)

    def test_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "telemetry.jsonl"
            p.write_text(self.lines([("perf-single", 0.0, 100)]), encoding="utf-8")
            self.assertIsNone(c.perf_energy(p))
            p.write_text("not json\n", encoding="utf-8")
            self.assertIsNone(c.perf_energy(p))
            self.assertIsNone(c.perf_energy(Path(td) / "missing.jsonl"))


class IdAndCommandTest(unittest.TestCase):
    def test_minute_precision_ids_unique(self):
        used = set()
        a = c.make_run_id(NOW, "w15", used, lambda r: False)
        b = c.make_run_id(NOW, "w11", used, lambda r: False)
        self.assertEqual(a, "20261111T2200Z-203a98-w15")
        self.assertEqual(b, "20261111T2200Z-203a98-w11")
        self.assertNotIn("2200Z2", a)                            # no seconds in the id

    def test_no_reuse_on_collision(self):
        used = {"20261111T2200Z-203a98-w15"}
        rid = c.make_run_id(NOW, "w15", used, lambda r: False)
        self.assertEqual(rid, "20261111T2201Z-203a98-w15")       # bumped by one minute

    def test_filesystem_collision_bumps(self):
        existing = {"20261111T2200Z-203a98-w15"}
        rid = c.make_run_id(NOW, "w15", set(), lambda r: r in existing)
        self.assertEqual(rid, "20261111T2201Z-203a98-w15")

    def test_arm_command_shape(self):
        arm = {"label": "adapt4", "purpose": "One knob: --adapt-every 4",
               "knob": {"arg": "--adapt-every", "value": "4"}, "pairs_with": "baseline"}
        cmd = c.arm_command("20261111T2200Z-203a98-adapt4",
                            Path("/t/20261111T2200Z-203a98-adapt4.json"),
                            Path("/runs/20261111T2200Z-203a98-adapt4"), arm, 150)
        self.assertEqual(cmd[0:2], ["python3", "scripts/bench_record.py"])
        self.assertIn("run", cmd)
        self.assertEqual(cmd[cmd.index("--kind") + 1], "config-test")
        self.assertEqual(cmd[cmd.index("--session") + 1], "203a98")
        self.assertEqual(cmd[cmd.index("--engine") + 1], c.ENGINE_PATH)
        i = cmd.index("--")
        trial = cmd[i + 1:]
        self.assertEqual(trial[0:2], ["python3", "scripts/strata_tuning_trial.py"])
        self.assertEqual(trial[trial.index("--cap-w") + 1], "150")
        self.assertEqual(trial[trial.index("--out") + 1], "/runs/20261111T2200Z-203a98-adapt4")


class GateTest(unittest.TestCase):
    def sample(self, **over):
        d = {"edge": 45.0, "junction": 50.0, "hbm": 46.0, "vrgfx": 44.0, "vrsoc": 43.0, "vrmem": 42.0,
             "rpm": 1800, "cap_w": 150.0}
        d.update(over)
        return d

    def test_all_good(self):
        ok, why = c.gate_ok(self.sample(), 150, 150.0, 10.0)
        self.assertTrue(ok, why)

    def test_each_temperature_gated(self):
        for k in c.TEMPS:
            ok, why = c.gate_ok(self.sample(**{k: 55.0}), 150, 150.0, 10.0)
            self.assertFalse(ok)
            self.assertIn(k, why)

    def test_blower_gated(self):
        self.assertFalse(c.gate_ok(self.sample(rpm=1000), 150, 150.0, 10.0)[0])
        self.assertTrue(c.gate_ok(self.sample(rpm=1001), 150, 150.0, 10.0)[0])

    def test_cap_gated(self):
        self.assertFalse(c.gate_ok(self.sample(cap_w=125.0), 150, 150.0, 10.0)[0])
        self.assertFalse(c.gate_ok(self.sample(cap_w=150.0), 150, 140.0, 10.0)[0])

    def test_stale_heartbeat_gated(self):
        # the boundary is the runner's HB_MAX_S (5.0 s): the campaign gate must not be looser
        self.assertFalse(c.gate_ok(self.sample(), 150, 150.0, 5.1)[0])
        self.assertTrue(c.gate_ok(self.sample(), 150, 150.0, 5.0)[0])


class OwnershipDecisionTest(unittest.TestCase):
    STARTED = dt.datetime(2026, 11, 11, 22, 10, 0, tzinfo=dt.timezone.utc)

    def test_absent_is_not_cleanup_and_not_a_problem(self):
        self.assertEqual(c.ownership_decision(None, None, self.STARTED, True, True), (False, None))

    def test_inspection_failure_is_a_problem_never_absence(self):
        need, why = c.ownership_decision(None, None, self.STARTED, False, True)
        self.assertFalse(need)
        self.assertIn("unit inspection", why)
        need, why = c.ownership_decision(None, None, self.STARTED, True, False)
        self.assertFalse(need)
        self.assertIn("container inspection", why)

    def test_preexisting_unit_refuses_cleanup(self):
        old = self.STARTED - dt.timedelta(hours=1)
        need, why = c.ownership_decision(old, None, self.STARTED, True, True)
        self.assertFalse(need)
        self.assertIn("predates", why)

    def test_preexisting_container_refuses_cleanup(self):
        old = self.STARTED - dt.timedelta(hours=1)
        need, why = c.ownership_decision(None, old, self.STARTED, True, True)
        self.assertFalse(need)
        self.assertIn("predates", why)

    def test_own_resources_are_cleaned(self):
        own = self.STARTED + dt.timedelta(seconds=5)
        self.assertEqual(c.ownership_decision(own, own, self.STARTED, True, True), (True, None))

    def test_timestamp_parsers(self):
        self.assertEqual(
            c.parse_unit_ts("Thu 2026-11-11 22:08:18 UTC"),
            dt.datetime(2026, 11, 11, 22, 8, 18, tzinfo=dt.timezone.utc))
        self.assertIsNone(c.parse_unit_ts("garbage"))
        self.assertEqual(
            c.parse_container_ts("2026-11-11T22:08:18.123456789Z"),
            dt.datetime(2026, 11, 11, 22, 8, 18, 123456, tzinfo=dt.timezone.utc))
        self.assertIsNone(c.parse_container_ts("garbage"))


class ReapTest(unittest.TestCase):
    def test_exact_argv_match_only(self):
        cfg = Path("$HOME/local-ai/results/tuning-203a98/20261111T2200Z-203a98-w11.json")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for pid, argv in (
                (101, b"python3\0scripts/strata_tuning_trial.py\0--config\0" + str(cfg).encode() + b"\0--out\0/x\0"),
                (102, b"python3\0scripts/strata_tuning_trial.py\0--config\0/other/arm.json\0"),
                (103, b"python3\0scripts/bench_record.py\0--config\0" + str(cfg).encode() + b"\0"),
            ):
                d = root / str(pid)
                d.mkdir()
                (d / "cmdline").write_bytes(argv)
            d = root / "999"                      # no cmdline: must be skipped, not crash
            d.mkdir()
            self.assertEqual(c.find_trial_pid(cfg, proc_root=root), 101)

    def test_no_match_returns_none(self):
        cfg = Path("/x/arm.json")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = root / "7"
            d.mkdir()
            (d / "cmdline").write_bytes(b"python3\0scripts/strata_tuning_trial.py\0--config\0/y.json\0")
            self.assertIsNone(c.find_trial_pid(cfg, proc_root=root))


class RecorderClosedTest(unittest.TestCase):
    def test_missing_or_running_is_not_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "manifest.json"
            self.assertFalse(c.recorder_closed(p))
            p.write_text(json.dumps({"status": "running"}), encoding="utf-8")
            self.assertFalse(c.recorder_closed(p))
            p.write_text("not json", encoding="utf-8")
            self.assertFalse(c.recorder_closed(p))

    def test_final_statuses_are_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "manifest.json"
            for status in ("done", "failed", "aborted", "tripped"):
                p.write_text(json.dumps({"status": status}), encoding="utf-8")
                self.assertTrue(c.recorder_closed(p), status)


class ArmTimeoutTest(unittest.TestCase):
    class DefaultRunner:
        WORK_S = 200.0
        RUNTIME_MAX_S = 240.0

    class LongRunner:
        WORK_S = 360.0
        RUNTIME_MAX_S = 400.0

    class SoakRunner:
        WORK_S = 840.0
        RUNTIME_MAX_S = 880.0

    class Bare:
        pass

    class ModeBudgetRunner:
        @staticmethod
        def mode_budget(long_context=False, soak_seconds=0):
            if soak_seconds:
                return (840.0, 880.0)
            if long_context:
                return (360.0, 400.0)
            return (200.0, 240.0)

    def test_default_450(self):
        self.assertEqual(c.arm_timeout(self.DefaultRunner), 450.0)

    def test_long_context_480(self):
        self.assertEqual(c.arm_timeout(self.LongRunner, long_context=True), 480.0)

    def test_soak_960(self):
        self.assertEqual(c.arm_timeout(self.SoakRunner, soak_seconds=600), 960.0)
        self.assertEqual(c.arm_timeout(self.LongRunner, soak_seconds=600), 960.0)

    def test_missing_constants_fallback_envelope(self):
        self.assertEqual(c.arm_timeout(self.Bare), 450.0)

    def test_mode_budget_is_the_source_of_truth(self):
        self.assertEqual(c.arm_timeout(self.ModeBudgetRunner), 450.0)
        self.assertEqual(c.arm_timeout(self.ModeBudgetRunner, long_context=True), 480.0)
        self.assertEqual(c.arm_timeout(self.ModeBudgetRunner, soak_seconds=600), 960.0)
        # soak precedence lives in mode_budget: long_context must not override it
        self.assertEqual(c.arm_timeout(self.ModeBudgetRunner, long_context=True, soak_seconds=600), 960.0)

    def test_mode_budget_drift_raises(self):
        class Drifted:
            @staticmethod
            def mode_budget(long_context=False, soak_seconds=0):
                return (900.0, 950.0)
        with self.assertRaises(AssertionError):
            c.arm_timeout(Drifted, soak_seconds=600)

    def test_runner_drift_raises_instead_of_silently_overrunning(self):
        class Drifted:
            WORK_S = 900.0
            RUNTIME_MAX_S = 950.0
        with self.assertRaises(AssertionError):
            c.arm_timeout(Drifted, soak_seconds=600)

    def test_runner_mode_flags_pass_through(self):
        arm = {"label": "x", "purpose": "p", "pairs_with": "baseline",
               "long_context": True, "soak_seconds": 600}
        cmd = c.arm_command("20261111T2200Z-203a98-x", Path("/t.json"), Path("/r"), arm, 150)
        trial = cmd[cmd.index("--") + 1:]
        self.assertIn("--long-context", trial)
        self.assertEqual(trial[trial.index("--soak-seconds") + 1], "600")

    def test_default_arm_passes_no_runner_mode_flags(self):
        arm = {"label": "adapt4", "purpose": "p", "pairs_with": "baseline"}
        cmd = c.arm_command("20261111T2200Z-203a98-adapt4", Path("/t.json"), Path("/r"), arm, 150)
        self.assertNotIn("--long-context", cmd)
        self.assertNotIn("--soak-seconds", cmd)


if __name__ == "__main__":
    unittest.main()
