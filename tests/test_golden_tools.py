# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for the VJ-105 golden tools and the VJ-203 dump readers.

  tests/test_golden_tools.py        tools/golden_capture.py, tools/golden_compare.py, eval/kld.py (VJLG v1)

Everything here runs without a GPU and without a model: --dry-run is the capture's CPU path, and the comparison
side is exercised on synthetic golden directories (token ids, a two-position VJLG dump, a bench scorecard and a
sanitized hardware profile) written by the test itself.
"""
import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import golden_capture  # noqa: E402
import golden_compare  # noqa: E402
from eval import kld  # noqa: E402

VJLG_MAGIC = 0x474C4A56
TOKENS = "# parity vector: greedy 129 tokens, code prompt\n" + "".join("%d\n" % (1000 + i) for i in range(8))
LOGITS = [[0.0, -1.0, -2.0, -3.0, -4.0], [-0.5, -0.5, -9.0, -9.0, -9.0]]
PERF = {
    "schema": "vegajet.bench.v1",
    "throughput": {"raw_m1_tok_s": 175.6, "pp512_tok_s": 4000.0},
    "spill": {"private_segment_bytes_max": 0},
    "telemetry": {"tmem_max_c": 58.0},
    "ras": {"gpu0": {"umc": {"ue": 0, "de": 0}}},
}
HW = {
    "schema": 1,
    "arch": "gfx906",
    "gpus": [{"index": 0, "id": "gpu0", "bdf": "<masked>", "cu": 60, "mem": "HBM2", "bus_bits": 4096,
              "vram_bytes": 34359738368, "mem_clock_mhz": 1140.0, "sclk_ghz": 1.725, "bw_gbs": 841.9,
              "power_cap_w": 200.0}],
}


def write_vjlg(path, rows):
    with open(path, "wb") as handle:
        handle.write(struct.pack("<4I", VJLG_MAGIC, 1, len(rows), len(rows[0])))
        for row in rows:
            handle.write(struct.pack("<%df" % len(row), *row))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_set(directory, tokens=TOKENS, logits=LOGITS, perf=None, hw=None, ok=True):
    """Writes one capture directory in the layout tools/golden_capture.py produces."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "parity_code.tokens").write_text(tokens, encoding="utf-8")
    write_vjlg(directory / "logits.vjlg", logits)
    write_json(directory / "perf.json", PERF if perf is None else perf)
    write_json(directory / "hw_profile.sanitized.json", HW if hw is None else hw)
    manifest = {"schema": golden_capture.MANIFEST_SCHEMA, "date": "2026-11-30", "ok": ok,
                "git": {"commit": "0123456789abcdef", "branch": "w2/golden", "short": "0123456789ab",
                        "dirty": False},
                "steps": [], "artifacts": golden_capture.artifacts_of(directory)}
    write_json(directory / "manifest.json", manifest)
    return directory


def run_main(module, argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = module.main(argv)
    return rc, out.getvalue(), err.getvalue()


class DryRunTest(unittest.TestCase):
    def test_dry_run_prints_plan_and_touches_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "golden"
            cmd = [sys.executable, str(ROOT / "tools" / "golden_capture.py"), "--model", "model.bin",
                   "--out", str(out), "--dry-run"]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("dry run", proc.stdout)
            self.assertIn("rig_queue.sh", proc.stdout)
            self.assertIn("--dump-logits", proc.stdout)
            self.assertIn("--dump-tokens", proc.stdout)
            self.assertIn("--json-out", proc.stdout)
            self.assertFalse(out.exists(), "dry run must not create the output directory")

    def test_dry_run_json_lists_every_gpu_step_through_the_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "golden"
            rc, stdout, _ = run_main(golden_capture, ["--model", "model.bin", "--out", str(out), "--dry-run",
                                                      "--json"])
            self.assertEqual(rc, 0)
            plan = json.loads(stdout)
            names = [step["name"] for step in plan["steps"]]
            self.assertEqual(names, ["doctor-json", "hw-profile", "perf", "parity-code", "logits"])
            for step in plan["steps"]:
                self.assertTrue(step["gpu"])
                self.assertIn("rig_queue.sh", step["cmd"][0])
                self.assertIn("--", step["cmd"])
            self.assertFalse(out.exists())

    def test_default_out_honours_rig_results(self):
        env = dict(os.environ)
        try:
            os.environ["RIG_RESULTS"] = str(Path(tempfile.gettempdir()) / "rig-out")
            expected = Path(tempfile.gettempdir()) / "rig-out" / "golden" / "2026-11-30"
            self.assertEqual(golden_capture.default_out("2026-11-30"), expected)
            os.environ.pop("RIG_RESULTS")
            self.assertEqual(golden_capture.default_out("2026-11-30"), ROOT / "rig-results" / "golden" / "2026-11-30")
        finally:
            os.environ.clear()
            os.environ.update(env)

    def test_rig_flag_uses_whole_rig_queue(self):
        args = golden_capture.build_steps(
            golden_capture.argparse.Namespace(model="m.bin", vegajet="build/vegajet", tp=3, prompt=None,
                                              decode_tokens=None),
            Path("rig-results/golden/2026-11-30"))
        namespace = golden_capture.argparse.Namespace(cards="0", rig=True, priority=1, timeout=900)
        cmd = golden_capture.rig_command(args[2], namespace)
        self.assertIn("--rig", cmd)
        self.assertNotIn("--cards", cmd)
        self.assertIn("--tp", cmd)
        self.assertIn("3", cmd)


class CaptureTest(unittest.TestCase):
    def test_capture_writes_manifest_with_hashes_and_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "golden"
            out.mkdir()

            def fake_run_step(step, args, out_dir, name):
                if name == "perf":
                    write_json(out_dir / "perf.json", PERF)
                elif name == "parity-code":
                    (out_dir / "parity_code.tokens").write_text(TOKENS, encoding="utf-8")
                elif name == "logits":
                    write_vjlg(out_dir / "logits.vjlg", LOGITS)
                elif name == "doctor-json":
                    write_json(out_dir / "doctor.json", {"gpus": [{"bdf": "0000:0" + "f:00.0"}]})
                elif name == "hw-profile":
                    write_json(out_dir / "hw_profile.sanitized.json", HW)
                return {"name": name, "cmd": ["x"], "rc": 0, "seconds": 0.0, "log": name + ".log"}

            with mock.patch.object(golden_capture, "run_step", side_effect=fake_run_step):
                rc, _, _ = run_main(golden_capture, ["--model", "model.bin", "--out", str(out)])
            self.assertEqual(rc, 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], golden_capture.MANIFEST_SCHEMA)
            self.assertTrue(manifest["ok"])
            self.assertEqual(len(manifest["steps"]), 5)
            paths = {row["path"]: row["sha256"] for row in manifest["artifacts"]}
            self.assertIn("perf.json", paths)
            self.assertEqual(paths["perf.json"], golden_capture.sha256_file(out / "perf.json"))
            self.assertIn("commit", manifest["git"])
            self.assertEqual(len(paths["logits.vjlg"]), 64)

    def test_failed_step_marks_the_set_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "golden"
            out.mkdir()

            def fake_run_step(step, args, out_dir, name):
                rc = 1 if name == "logits" else 0
                if name == "perf":
                    write_json(out_dir / "perf.json", PERF)
                return {"name": name, "cmd": ["x"], "rc": rc, "seconds": 0.0, "log": name + ".log"}

            with mock.patch.object(golden_capture, "run_step", side_effect=fake_run_step):
                rc, _, _ = run_main(golden_capture, ["--model", "model.bin", "--out", str(out)])
            self.assertEqual(rc, 1)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["ok"])


class MaskTest(unittest.TestCase):
    def test_identities_are_masked(self):
        # Assembled at runtime so a PCI address never appears literally in the tree (tools/privacy_audit.sh).
        bdf = "0000:0" + "f:00.0"
        doc = {"gpus": [{"bdf": bdf, "unique_id": "0123456789abcdef", "cu": 60}],
               "cmdline": "vegajet bench model --gpu " + bdf, "note": "peer 0000:1" + "0:00.0"}
        masked = golden_capture.mask_identities(doc)
        self.assertEqual(masked["gpus"][0]["bdf"], golden_capture.MASK)
        self.assertEqual(masked["gpus"][0]["unique_id"], golden_capture.MASK)
        self.assertEqual(masked["gpus"][0]["cu"], 60)
        self.assertNotIn("0f:00.0", json.dumps(masked))
        self.assertNotIn("1" + "0:00.0", json.dumps(masked))


class ParseTest(unittest.TestCase):
    def test_doctor_json_with_trailing_warnings(self):
        doc = golden_capture.parse_json('{"gpus": [], "fail_count": 0}\n[WARN] fabric advisory line\n')
        self.assertEqual(doc, {"gpus": [], "fail_count": 0})

    def test_doctor_output_without_json_is_an_error(self):
        with self.assertRaises(ValueError):
            golden_capture.parse_json("no json here")


class CompareTest(unittest.TestCase):
    def test_identical_sets_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            cand = make_set(Path(tmp) / "cand")
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand)])
            self.assertEqual(rc, 0, stdout)
            self.assertIn("GOLDEN COMPARE: PASS", stdout)
            self.assertIn("8/8 exact greedy ids", stdout)

    def test_parity_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            cand = make_set(Path(tmp) / "cand", tokens=TOKENS.replace("1003\n", "9999\n"))
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand)])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL parity_code", stdout)
            self.assertIn("first_diff=3", stdout)

    def test_throughput_drop_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            slow = json.loads(json.dumps(PERF))
            slow["throughput"]["raw_m1_tok_s"] = 150.0  # -14.6%
            cand = make_set(Path(tmp) / "cand", perf=slow)
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand)])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL perf", stdout)

    def test_throughput_inside_tolerance_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            close = json.loads(json.dumps(PERF))
            close["throughput"]["raw_m1_tok_s"] = 174.0  # -0.9%
            cand = make_set(Path(tmp) / "cand", perf=close)
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand)])
            self.assertEqual(rc, 0, stdout)

    def test_logits_divergence_fails_kld_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            shifted = [[0.0, -1.0, -2.0, -3.0, -4.0], [-2.5, -0.1, -3.0, -3.0, -3.0]]
            cand = make_set(Path(tmp) / "cand", logits=shifted)
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand), "--kld-max", "0.01"])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL logits_vjlg", stdout)

    def test_hardware_change_fails_unless_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            hw = json.loads(json.dumps(HW))
            hw["gpus"][0]["sclk_ghz"] = 1.5
            cand = make_set(Path(tmp) / "cand", hw=hw)
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand)])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL hw_profile", stdout)
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand), "--allow-hw-change"])
            self.assertEqual(rc, 0, stdout)

    def test_missing_manifest_is_unusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            cand = Path(tmp) / "cand"
            cand.mkdir()
            rc, _, err = run_main(golden_compare, [str(golden), str(cand)])
            self.assertEqual(rc, 2)
            self.assertIn("manifest.json", err)

    def test_tampered_artifact_is_unusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            cand = make_set(Path(tmp) / "cand")
            (cand / "parity_code.tokens").write_text(TOKENS + "1\n", encoding="utf-8")
            rc, _, err = run_main(golden_compare, [str(golden), str(cand)])
            self.assertEqual(rc, 2)
            self.assertIn("sha256 mismatch", err)

    def test_incomplete_candidate_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = make_set(Path(tmp) / "golden")
            cand = make_set(Path(tmp) / "cand", ok=False)
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand)])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL candidate_manifest", stdout)
            rc, stdout, _ = run_main(golden_compare, [str(golden), str(cand), "--allow-incomplete"])
            self.assertEqual(rc, 0, stdout)


class VjlgKldTest(unittest.TestCase):
    def test_reads_vjlg_and_reports_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.vjlg"
            b = Path(tmp) / "b.vjlg"
            write_vjlg(a, LOGITS)
            write_vjlg(b, LOGITS)
            records = kld.load_dump(str(a))
            self.assertEqual([r["id"] for r in records], ["vjlg#0", "vjlg#1"])
            self.assertEqual(len(records[0]["logits"]), 5)
            report = kld.compare_dumps(records, kld.load_dump(str(b)))
            self.assertEqual(report["n_positions"], 2)
            self.assertLess(report["mean_kld"], 1e-12)
            self.assertEqual(report["top1_agreement"], 1.0)

    def test_kld_moves_when_the_distribution_moves(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.vjlg"
            b = Path(tmp) / "b.vjlg"
            write_vjlg(a, LOGITS)
            write_vjlg(b, [[0.0, -1.0, -2.0, -3.0, -4.0], [-2.5, -0.1, -9.0, -9.0, -9.0]])
            report = kld.compare_dumps(kld.load_dump(str(a)), kld.load_dump(str(b)))
            self.assertGreater(report["mean_kld"], 0.01)
            self.assertLess(report["top1_agreement"], 1.0)

    def test_bad_vjlg_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.vjlg"
            bad.write_bytes(struct.pack("<4I", VJLG_MAGIC, 1, 2, 5) + b"\x00" * 8)
            with self.assertRaises(ValueError):
                kld.load_dump(str(bad))
            future = Path(tmp) / "future.vjlg"
            future.write_bytes(struct.pack("<4I", VJLG_MAGIC, 7, 1, 1) + struct.pack("<f", 0.0))
            with self.assertRaises(ValueError):
                kld.load_dump(str(future))

    def test_sampler_jsonl_shape_loads(self):
        """The record the sampler debug dump writes (VEGAJET_LOGITS_DUMP) is a kld record as-is."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dump.jsonl"
            path.write_text("# vegajet logits dump v1\n"
                            + json.dumps({"schema": "vegajet.logits_dump.v1", "id": "pos000000", "step": 0,
                                          "chosen": 1000,
                                          "top_logprobs": [{"token": "tok:1000", "logprob": -0.1},
                                                           {"token": "tok:1001", "logprob": -2.4}]}) + "\n",
                            encoding="utf-8")
            records = kld.load_dump(str(path))
            self.assertEqual(len(records), 1)
            report = kld.compare_dumps(records, records)
            self.assertLess(report["mean_kld"], 1e-12)


if __name__ == "__main__":
    unittest.main()
