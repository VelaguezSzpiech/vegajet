"""Unit tests for the strata config-trial runner: safety reasons, correctness parser, cleanup targeting.

No GPU, server, unit or container is touched: subprocesses are mocked and the guard API is never imported.
Run:  python3 -m unittest test_strata_tuning_trial -v   (from $HOME/local-ai/scripts)
"""
import unittest
import json, subprocess, tempfile, threading, time
from pathlib import Path
from unittest import mock

import strata_tuning_trial as trial

SAMPLE = (50.0, 55.0, 48.0, 120.0, 1400.0, 900.0, 60, 45.0, 46.0, 44.0, 2600)  # edge..busy, VRx3, rpm
EXPECTED = {"add": 6912, "mul": 408, "c1": "strata", "c2": 203, "c3": 98}


class SafetyReasonTest(unittest.TestCase):
    def test_healthy(self):
        self.assertEqual(trial.safety_reason(SAMPLE, 150.0, 1.0, False, 0), (None, 0))

    def test_read_failure(self):
        self.assertEqual(trial.safety_reason(None, 150.0, 1.0, False, 0), ("telemetry read failed", 0))

    def test_cap_mismatch(self):
        reason, pin = trial.safety_reason(SAMPLE, 149.0, 1.0, False, 0)
        self.assertIn("149.0", reason)
        self.assertEqual(pin, 0)

    def test_junction_cutoff(self):
        s = list(SAMPLE)
        s[1] = 85.0
        self.assertIn("junction", trial.safety_reason(tuple(s), 150.0, 1.0, False, 0)[0])

    def test_75c_cutoff_on_all_other_temps(self):
        for idx in (0, 2, 7, 8, 9):  # edge, hbm, vrgfx, vrsoc, vrmem
            s = list(SAMPLE)
            s[idx] = 75.0
            reason, _ = trial.safety_reason(tuple(s), 150.0, 1.0, False, 0)
            self.assertIsNotNone(reason)

    def test_fan_minimum(self):
        s = list(SAMPLE)
        s[10] = 499
        self.assertIn("fan", trial.safety_reason(tuple(s), 150.0, 1.0, False, 0)[0])

    def test_heartbeat_stale(self):
        self.assertIn("heartbeat", trial.safety_reason(SAMPLE, 150.0, 5.1, False, 0)[0])

    def test_latch(self):
        self.assertIn("latch", trial.safety_reason(SAMPLE, 150.0, 1.0, True, 0)[0])

    def test_clock_collapse_counts_to_trip(self):
        pinned = (45.0, 50.0, 45.0, 100.0, 900.0, 350.0, 95, 45.0, 46.0, 44.0, 2600)
        pin = 0
        for i in range(1, 5):
            reason, pin = trial.safety_reason(pinned, 150.0, 1.0, False, pin)
            self.assertIsNone(reason)
            self.assertEqual(pin, i)
        reason, pin = trial.safety_reason(pinned, 150.0, 1.0, False, pin)
        self.assertIn("collapse", reason)
        self.assertEqual(pin, 5)

    def test_clock_collapse_resets_on_recovery(self):
        pinned = (45.0, 50.0, 45.0, 100.0, 900.0, 350.0, 95, 45.0, 46.0, 44.0, 2600)
        _, pin = trial.safety_reason(pinned, 150.0, 1.0, False, 0)
        _, pin = trial.safety_reason(SAMPLE, 150.0, 1.0, False, pin)
        self.assertEqual(pin, 0)


class CorrectnessParserTest(unittest.TestCase):
    def test_plain_json(self):
        text = '{"add":6912,"mul":408,"c1":"strata","c2":203,"c3":98}'
        self.assertEqual(trial.parse_correctness(text, EXPECTED), EXPECTED)

    def test_fenced_json(self):
        text = 'Here you go:\n```json\n{"add": 6912, "mul": 408, "c1": "strata", "c2": 203, "c3": 98}\n```'
        self.assertIsNone(trial.parse_correctness(text, EXPECTED))

    def test_wrong_arithmetic_fails(self):
        text = '{"add":6913,"mul":408,"c1":"strata","c2":203,"c3":98}'
        self.assertIsNone(trial.parse_correctness(text, EXPECTED))

    def test_extra_field_fails(self):
        text = '{"add":6912,"mul":408,"c1":"strata","c2":203,"c3":98,"x":1}'
        self.assertIsNone(trial.parse_correctness(text, EXPECTED))

    def test_no_json_fails(self):
        self.assertIsNone(trial.parse_correctness("not json at all", EXPECTED))


class CleanupTest(unittest.TestCase):
    def test_exact_argv_targets_only_own_names(self):
        run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
        with mock.patch.object(trial.subprocess, "run", run):
            trial.cleanup()
        self.assertEqual([c.args[0] for c in run.call_args_list],
                         [["systemctl", "--user", "stop", trial.UNIT],
                          ["sudo", "-n", "docker", "rm", "-f", trial.CONTAINER]])

    def test_custom_names_only_their_own_container(self):
        run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
        with mock.patch.object(trial.subprocess, "run", run):
            trial.cleanup(unit="u-1", container="c-1")
        docker = [c for c in run.call_args_list if "docker" in c.args[0]]
        self.assertEqual(len(docker), 1)
        self.assertEqual(docker[0].args[0], ["sudo", "-n", "docker", "rm", "-f", "c-1"])
        self.assertNotIn("strata-serve", docker[0].args[0])  # never touches the production name

    def test_bounded_timeouts(self):
        run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
        with mock.patch.object(trial.subprocess, "run", run):
            trial.cleanup()
        for c in run.call_args_list:
            self.assertLessEqual(c.kwargs.get("timeout", 1e9), 30)

    def test_failures_are_not_fatal(self):
        with mock.patch.object(trial.subprocess, "run", side_effect=OSError("boom")):
            trial.cleanup()  # must not raise


class StreamProgressTest(unittest.TestCase):
    def test_progress_is_recorded_without_becoming_first_token(self):
        from io import BytesIO
        lines = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [], "prompt_progress": {"total": 100, "cache": 0, "processed": 40, "time_ms": 10}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"prompt_n": 100}},
        ]
        body = b"".join(("data: " + json.dumps(x) + "\n\n").encode() for x in lines) + b"data: [DONE]\n\n"
        callback = mock.Mock()
        with mock.patch.object(trial.urllib.request, "urlopen", return_value=BytesIO(body)) as open_url:
            result = trial.stream_chat("http://localhost/test", {}, time.monotonic() + 10, callback)
        self.assertTrue(json.loads(open_url.call_args.args[0].data)["return_progress"])
        self.assertEqual(result["prompt_progress"][0]["processed"], 40)
        self.assertEqual(result["engine_timings"], {"prompt_n": 100})
        self.assertEqual(result["text"], "ok")
        callback.assert_called_once_with()

    def test_eof_alone_does_not_complete_stream(self):
        from io import BytesIO
        with mock.patch.object(trial.urllib.request, "urlopen", return_value=BytesIO(b"")):
            result = trial.stream_chat("http://localhost/test", {}, time.monotonic() + 10)
        self.assertFalse(result["completed"])

    def test_done_requires_normal_finish_reason(self):
        from io import BytesIO
        for finish in (None, "error", "stop", "length"):
            with self.subTest(finish=finish):
                event = {"choices": [{"delta": {"content": "partial"}, "finish_reason": finish}]}
                body = ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
                with mock.patch.object(trial.urllib.request, "urlopen", return_value=BytesIO(body)):
                    result = trial.stream_chat("http://localhost/test", {}, time.monotonic() + 10)
                self.assertEqual(result["completed"], finish in ("stop", "length"))


class PromptTest(unittest.TestCase):
    def test_prompts_are_repeatable_numbered_records(self):
        for kind in ("text", "code"):
            first, second = trial.gen_prompt(kind), trial.gen_prompt(kind)
            self.assertEqual(first, second)
            self.assertIn("record 1:" if kind == "text" else "Record(id=1,", first)
            self.assertIn("record 200" if kind == "text" else "id=200", first)


class IntegrationBoundaryTest(unittest.TestCase):
    def test_failed_preflight_never_cleans_up_existing_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text("{}")
            with mock.patch.object(trial, "preflight_reason", return_value="existing owner"), \
                 mock.patch.object(trial, "cleanup") as cleanup:
                self.assertEqual(trial.run(str(cfg), tmp), 1)
            cleanup.assert_not_called()

    def test_energy_error_cannot_bypass_owned_cleanup(self):
        def monitor(state, *args):
            state["monitor_ready"].set()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text("{}")
            with mock.patch.object(trial, "preflight_reason", return_value=None), \
                 mock.patch.object(trial, "_guard") as guard, \
                 mock.patch.object(trial, "telemetry_loop", side_effect=monitor), \
                 mock.patch.object(trial, "launch", return_value=None), \
                 mock.patch.object(trial, "wait_ready", return_value="test stop"), \
                 mock.patch.object(trial, "cleanup", return_value=[]) as cleanup, \
                 mock.patch.object(trial, "attach_energy", side_effect=ValueError("bad sample")), \
                 mock.patch.object(trial, "telemetry_health", return_value={"samples": 1}):
                guard.return_value.find_mi50.return_value = ("hw", "dev")
                self.assertEqual(trial.run(str(cfg), tmp), 1)
                cleanup.assert_called_once_with()
                verdict = json.loads((Path(tmp) / "verdict.json").read_text())
                self.assertTrue(verdict["reason"].startswith("energy measurement failed"))

    def test_health_and_status_use_get_not_numeric_post_payload(self):
        state = {"fail": None, "stop": threading.Event()}
        with mock.patch.object(trial, "sh_out", return_value=(0, "active")), \
             mock.patch.object(trial, "post_get", return_value={"loaded": True}) as get:
            self.assertIsNone(trial.wait_ready(state, time.monotonic()))
            get.assert_called_once_with(trial.BASE + "/health", timeout=2.0)
        with mock.patch.object(trial, "post_get", return_value={}) as get:
            self.assertIsNone(trial.status_check({}, {}))
            get.assert_called_once_with(trial.BASE + "/v1/status", timeout=5.0)

    def test_monitor_stops_owned_load_immediately_on_thermal_failure(self):
        hot = list(SAMPLE)
        hot[1] = 85
        state = {"fail": None, "phase": "prefill", "stop": threading.Event(), "owned": True,
                 "t0": time.monotonic(), "monitor_ready": threading.Event()}
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(trial, "_guard") as guard, \
             mock.patch.object(trial, "read_cap", return_value=150), \
             mock.patch.object(trial, "hb_age", return_value=0), \
             mock.patch.object(trial, "latch_present", return_value=False), \
             mock.patch.object(trial, "emergency_stop") as stop:
            guard.return_value.read_sample.return_value = tuple(hot)
            trial.telemetry_loop(state, "hw", "dev", str(Path(tmp) / "telemetry"))
            self.assertIn("junction", state["fail"])
            stop.assert_called_once_with(state)

    def test_failed_perf_request_cannot_pass(self):
        state = {"fail": None}
        verdict = {"notes": []}
        with mock.patch.object(trial, "one_perf", return_value={"error": "timeout"}), \
             mock.patch.object(trial, "log_size", return_value=0), \
             mock.patch.object(trial, "log_tail", return_value=(1, [{}, {}])):
            self.assertIn("failed", trial.perf({}, state, "unused", time.monotonic(), verdict))

    def test_failed_launch_never_cleans_up(self):
        # A failed launch must never mark ownership, so cleanup cannot stop a pre-existing unit.
        def _ready_monitor(state, hwmon, devdir, path):
            state["monitor_ready"].set()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text("{}")
            with mock.patch.object(trial, "preflight_reason", return_value=None), \
                 mock.patch.object(trial, "_guard") as guard, \
                 mock.patch.object(trial, "telemetry_loop", side_effect=_ready_monitor), \
                 mock.patch.object(trial, "launch", return_value="systemd-run failed: boom"), \
                 mock.patch.object(trial, "cleanup") as cleanup:
                guard.return_value.find_mi50.return_value = ("hw", "dev")
                self.assertEqual(trial.run(str(cfg), tmp), 1)
            cleanup.assert_not_called()


class PhasePinTest(unittest.TestCase):
    def test_decode_low_clocks_never_trip(self):
        pinned = (45.0, 50.0, 45.0, 100.0, 900.0, 350.0, 95, 45.0, 46.0, 44.0, 2600)
        pin = 0
        for _ in range(10):  # consecutive decode-phase samples at collapsed clocks
            pin = trial.phase_pin({"prefill_count": 0}, pin)
            reason, pin = trial.safety_reason(pinned, 150.0, 1.0, False, pin)
            self.assertIsNone(reason)
            self.assertLessEqual(pin, 1)

    def test_prefill_low_clocks_still_accumulate(self):
        pinned = (45.0, 50.0, 45.0, 100.0, 900.0, 350.0, 95, 45.0, 46.0, 44.0, 2600)
        pin = 0
        for _ in range(4):
            pin = trial.phase_pin({"prefill_count": 1}, pin)
            reason, pin = trial.safety_reason(pinned, 150.0, 1.0, False, pin)
            self.assertIsNone(reason)
        reason, pin = trial.safety_reason(pinned, 150.0, 1.0, False, pin)
        self.assertIn("collapse", reason)


class EnergyTest(unittest.TestCase):
    def test_constant_power_linear(self):
        samples = [(float(i), 100.0) for i in range(11)]
        joules, reason = trial._integrate_power(samples, 0.0, 10.0)
        self.assertIsNone(reason)
        self.assertAlmostEqual(joules, 1000.0, places=3)

    def test_interpolates_endpoints(self):
        # power = t (W), sampled every 1 s; request [2.5, 7.5] => integral of t dt = 25 J.
        samples = [(float(i), float(i)) for i in range(11)]
        joules, reason = trial._integrate_power(samples, 2.5, 7.5)
        self.assertIsNone(reason)
        self.assertAlmostEqual(joules, 25.0, places=3)

    def test_gap_exceeding_max_rejected(self):
        samples = [(0.0, 100.0), (1.0, 100.0), (5.0, 100.0), (6.0, 100.0)]  # 4 s hole at 1..5
        joules, reason = trial._integrate_power(samples, 0.0, 6.0)
        self.assertIsNone(joules)
        self.assertIn("gap", reason)

    def test_no_extrapolate_start(self):
        samples = [(5.0, 100.0), (6.0, 100.0)]
        joules, reason = trial._integrate_power(samples, 0.0, 6.0)
        self.assertIsNone(joules)
        self.assertIn("start", reason)

    def test_no_extrapolate_end(self):
        samples = [(0.0, 100.0), (1.0, 100.0)]
        joules, reason = trial._integrate_power(samples, 0.0, 6.0)
        self.assertIsNone(joules)
        self.assertIn("end", reason)

    def test_insufficient_samples(self):
        joules, reason = trial._integrate_power([(0.0, 100.0)], 0.0, 10.0)
        self.assertIsNone(joules)
        self.assertIn("fewer than two", reason)

    def test_attach_tokens_per_gpu_joule(self):
        samples = [(float(i), 100.0) for i in range(11)]
        rec = {"start_epoch_s": 0.0, "end_epoch_s": 10.0,
               "log_timings": {"prompt": "1000", "generated": "500"}}
        trial._attach_request_energy(rec, samples)
        self.assertEqual(rec["gpu_energy_j"], 1000.0)
        self.assertIsNone(rec["gpu_energy_reason"])
        self.assertEqual(rec["prompt_tokens"], 1000)
        self.assertEqual(rec["generated_tokens"], 500)
        self.assertAlmostEqual(rec["prompt_tokens_per_gpu_j"], 1.0)
        self.assertAlmostEqual(rec["generated_tokens_per_gpu_j"], 0.5)

    def test_attach_missing_timestamps_null(self):
        rec = {"start_epoch_s": None, "end_epoch_s": None}
        trial._attach_request_energy(rec, [])
        self.assertIsNone(rec["gpu_energy_j"])
        self.assertEqual(rec["gpu_energy_reason"], "request timestamps missing")


class LongContextTest(unittest.TestCase):
    def test_prompt_is_deterministic_1000_records(self):
        first, second = trial.long_context_prompt(), trial.long_context_prompt()
        self.assertEqual(first, second)
        self.assertIn("record 1:", first)
        self.assertIn("record 1000:", first)
        self.assertNotIn("record 1001:", first)

    def test_expected_values_follow_formula(self):
        exp = trial.long_context_expected()
        self.assertEqual(exp["r17"], {"key": 17 * 17 + 1, "value": 17 * 17})
        self.assertEqual(exp["r503"]["key"], 503 * 17 + 1)
        self.assertEqual(exp["r997"]["value"], 997 * 997)

    def test_parse_exact_json_pass(self):
        self.assertEqual(trial.parse_long_context(json.dumps(trial.long_context_expected())),
                         trial.long_context_expected())

    def test_parse_wrong_value_fails(self):
        wrong = trial.long_context_expected()
        wrong["r17"]["key"] = 999
        self.assertIsNone(trial.parse_long_context(json.dumps(wrong)))

    def test_parse_extra_field_fails(self):
        wrong = trial.long_context_expected()
        wrong["extra"] = 1
        self.assertIsNone(trial.parse_long_context(json.dumps(wrong)))

    def test_parse_non_json_fails(self):
        self.assertIsNone(trial.parse_long_context("not json"))


class SoakPromptTest(unittest.TestCase):
    def test_soak_prompt_1000_unique_records(self):
        p = trial.soak_prompt(3)
        self.assertIn("Record 3-0:", p)
        self.assertIn("Record 3-999:", p)
        self.assertNotIn("Record 3-1000:", p)
        self.assertIn("Explain an indexing design", p)

    def test_soak_prompt_prefix_changes_per_request(self):
        self.assertIn("Record 0-0:", trial.soak_prompt(0))
        self.assertIn("Record 1-0:", trial.soak_prompt(1))
        self.assertNotEqual(trial.soak_prompt(0), trial.soak_prompt(1))


class CliDefaultTest(unittest.TestCase):
    def test_defaults_unchanged_and_modes_explicit(self):
        with mock.patch.object(trial, "run", return_value=0) as run, \
             mock.patch.object(trial.signal, "signal"):
            trial.main(["--config", "c.json", "--out", "d"])
        self.assertEqual(run.call_args[0][2:], (False, 0))  # long_context, soak_seconds

        with mock.patch.object(trial, "run", return_value=0) as run, \
             mock.patch.object(trial.signal, "signal"):
            trial.main(["--config", "c.json", "--out", "d", "--long-context"])
        self.assertEqual(run.call_args[0][2:], (True, 0))

        with mock.patch.object(trial, "run", return_value=0) as run, \
             mock.patch.object(trial.signal, "signal"):
            trial.main(["--config", "c.json", "--out", "d", "--soak-seconds", "600"])
        self.assertEqual(run.call_args[0][2:], (False, 600))


if __name__ == "__main__":
    unittest.main()
