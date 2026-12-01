#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only unit tests for tools/vj208_qualify_harness.py (VJ-208)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "tools" / "vj208_qualify_harness.py"


def run_harness(*args: str, env_override: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Ensure ambient rig env vars do not affect isolated unit tests.
    for key in ("VJ208_MODE", "VJ208_REQUESTS", "VJ208_GOLDEN", "VJ208_RIG_HARNESS"):
        env.pop(key, None)
    if env_override:
        env.update(env_override)
    return subprocess.run(
        [sys.executable, str(HARNESS), *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


def write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class TestVj208QualifyHarness(unittest.TestCase):
    def test_harness_is_executable_and_self_tests_pass(self) -> None:
        self.assertTrue(os.access(HARNESS, os.X_OK), "tools/vj208_qualify_harness.py must be executable")
        proc = run_harness("--self-test")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["tool"], "vj208_qualify_harness")
        self.assertEqual(doc["status"], "SELF_TEST_PASS")
        self.assertEqual(len(doc["cases"]), 6)
        self.assertEqual(doc["cases"][0]["case"], "bench_failure_tail_retained")

    def test_mock_mode_pass_and_json_out(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vj208-test-") as td:
            json_out = Path(td) / "out" / "report.json"
            proc = run_harness(
                "--mock",
                "--requests", "256",
                "--ring-slots", "16",
                "--max-slot-us", "500.0",
                "--min-gb-s", "1.0",
                "--json-out", str(json_out),
                "--json",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(json_out.is_file())
            doc = json.loads(proc.stdout)
            self.assertEqual(json.loads(json_out.read_text(encoding="utf-8")), doc)
            self.assertEqual(doc["schema"], "vegajet.vj208_qualify.v1")
            self.assertTrue(doc["passed"])
            self.assertEqual(doc["verdict"], "PASS")
            self.assertEqual(doc["ring"]["acquired"], 256)
            self.assertEqual(doc["ring"]["released"], 256)
            self.assertEqual(doc["ring"]["leaked_leases"], 0)
            self.assertGreaterEqual(doc["ring"]["wraps"], 2)
            self.assertLessEqual(doc["latency_us"]["p99"], 500.0)
            self.assertGreaterEqual(doc["bandwidth"]["gb_s"], 1.0)
            self.assertEqual(doc["ras_ecc"]["ue_delta"], 0)
            self.assertEqual(doc["ras_ecc"]["de_delta"], 0)

    def test_mock_mode_rejects_budget_and_floor_violations(self) -> None:
        proc_lat = run_harness("--mock", "--requests", "64", "--max-slot-us", "5.0", "--json")
        self.assertEqual(proc_lat.returncode, 1)
        lat_doc = json.loads(proc_lat.stdout)
        self.assertFalse(lat_doc["passed"])
        self.assertFalse(lat_doc["checks"]["slot_latency_p99"]["passed"])

        proc_bw = run_harness("--mock", "--requests", "64", "--min-gb-s", "100000.0", "--json")
        self.assertEqual(proc_bw.returncode, 1)
        bw_doc = json.loads(proc_bw.stdout)
        self.assertFalse(bw_doc["passed"])
        self.assertFalse(bw_doc["checks"]["bandwidth_floor"]["passed"])

    def test_bench_bin_offload_bench_text_format_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vj208-bench-") as td:
            tmp = Path(td)
            drm = tmp / "drm"
            ras = drm / "card0" / "device" / "ras"
            ras.mkdir(parents=True)
            (ras / "sdma_err_count").write_text("ue: 0\nde: 0\nce: 0\n", encoding="utf-8")

            bench = write_executable(
                tmp / "fake_offload_bench.py",
                "#!/usr/bin/env python3\n"
                "import os, sys\n"
                "assert os.environ.get('VEGAJET_OFFLOAD_L3_CPU') == '1'\n"
                "assert os.environ.get('VJ208_MODE') == 'kfd-sdma'\n"
                "assert os.environ.get('VJ208_REQUESTS') == '64'\n"
                "assert sys.argv[1] == 'kfd-sdma', sys.argv\n"
                "print('L3 queued us/expert=92.5 rows=512 cols=4096 hugetlb=0 numa_bound=1 affinity=1')\n"
                "print('L3 GEMV us/expert=81.2')\n",
            )
            proc = run_harness(
                "--bench-bin", str(bench),
                "--mode", "kfd-sdma",
                "--requests", "64",
                "--max-slot-us", "200.0",
                "--min-gb-s", "5.0",
                "--drm-root", str(drm),
                "--json",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            doc = json.loads(proc.stdout)
            self.assertTrue(doc["passed"])
            self.assertEqual(doc["ring"]["acquired"], 64)
            self.assertEqual(doc["ring"]["released"], 64)
            self.assertAlmostEqual(doc["latency_us"]["p99"], 92.5, places=3)
            self.assertGreater(doc["bandwidth"]["gb_s"], 5.0)
            self.assertTrue(doc["ras_ecc"]["delta_zero"])

    def test_compute_copy_return_cannot_qualify_kfd_sdma(self) -> None:
        # A bench that is green on every ring gate but returned through a compute copy (no SDMA queue) measured the
        # ring, not VJ-208's SDMA return path: kfd-sdma must FAIL and say why.
        with tempfile.TemporaryDirectory(prefix="vj208-bench-") as td:
            tmp = Path(td)
            drm = tmp / "drm"
            ras = drm / "card0" / "device" / "ras"
            ras.mkdir(parents=True)
            (ras / "sdma_err_count").write_text("ue: 0\nde: 0\nce: 0\n", encoding="utf-8")
            doc_json = json.dumps({
                "schema": "vj208_bench_v1", "mode": "kfd-sdma", "engine": "kfd-userptr-aql-h2d-d2h",
                "return_engine": "compute-copy", "sdma_qualified": False, "card": "gfx906", "slot_count": 16,
                "requests": 8, "acquired": 8, "released": 8, "registration_count": 1, "unregister_count": 1,
                "chunk_cap_bytes": 4194304, "p50_slot_us": 10.0, "p95_slot_us": 11.0, "p99_slot_us": 12.0,
                "max_slot_us": 12.0, "worst_abs_error": 1e-7, "returned_bytes": 8 << 30, "bandwidth_gb_s": 50.0,
                "slot_latencies_us": [10.0] * 8})
            bench = write_executable(
                tmp / "fake_offload_bench.py",
                "#!/usr/bin/env python3\n"
                f"print({doc_json!r})\n",
            )
            proc = run_harness(
                "--bench-bin", str(bench), "--mode", "kfd-sdma", "--requests", "8",
                "--max-slot-us", "200.0", "--min-gb-s", "1.0", "--drm-root", str(drm), "--json",
            )
            self.assertNotEqual(proc.returncode, 0, msg=proc.stdout)
            doc = json.loads(proc.stdout)
            self.assertFalse(doc["passed"])
            self.assertEqual(doc["verdict"], "FAIL")
            self.assertTrue(any("not SDMA" in f for f in doc["failures"]), doc["failures"])

    def test_bench_bin_leaked_lease_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vj208-leak-") as td:
            tmp = Path(td)
            drm = tmp / "drm"
            ras = drm / "card0" / "device" / "ras"
            ras.mkdir(parents=True)
            (ras / "umc_err_count").write_text("ue: 0\nde: 0\nce: 0\n", encoding="utf-8")

            bench = write_executable(
                tmp / "leak_bench.py",
                "#!/usr/bin/env python3\n"
                "import json\n"
                "print(json.dumps({\n"
                "  'slot_count': 16,\n"
                "  'requests': 100,\n"
                "  'acquired': 100,\n"
                "  'released': 98,\n"
                "  'slot_latencies_us': [60.0, 75.0, 90.0],\n"
                "  'bandwidth_gb_s': 14.2,\n"
                "}))\n",
            )
            proc = run_harness(
                "--bench-bin", str(bench),
                "--drm-root", str(drm),
                "--json",
            )
            self.assertEqual(proc.returncode, 1)
            doc = json.loads(proc.stdout)
            self.assertFalse(doc["passed"])
            self.assertEqual(doc["ring"]["leaked_leases"], 2)
            self.assertFalse(doc["checks"]["lease_balance"]["passed"])

    def test_bench_bin_ras_ecc_delta_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vj208-ras-") as td:
            tmp = Path(td)
            drm = tmp / "drm"
            ras = drm / "card0" / "device" / "ras"
            ras.mkdir(parents=True)
            err_file = ras / "sdma_err_count"
            err_file.write_text("ue: 0\nde: 0\nce: 0\n", encoding="utf-8")

            bench = write_executable(
                tmp / "ras_mutating_bench.py",
                "#!/usr/bin/env python3\n"
                "import json\n"
                "from pathlib import Path\n"
                f"Path({str(err_file)!r}).write_text('ue: 1\\nde: 2\\nce: 0\\n', encoding='utf-8')\n"
                "print(json.dumps({\n"
                "  'slot_count': 16,\n"
                "  'requests': 64,\n"
                "  'acquired': 64,\n"
                "  'released': 64,\n"
                "  'slot_latencies_us': [80.0, 90.0],\n"
                "  'bandwidth_gb_s': 12.0,\n"
                "}))\n",
            )
            proc = run_harness(
                "--bench-bin", str(bench),
                "--drm-root", str(drm),
                "--json",
            )
            self.assertEqual(proc.returncode, 1)
            doc = json.loads(proc.stdout)
            self.assertFalse(doc["passed"])
            self.assertEqual(doc["ras_ecc"]["ue_delta"], 1)
            self.assertEqual(doc["ras_ecc"]["de_delta"], 2)
            self.assertFalse(doc["checks"]["ras_ecc_delta"]["passed"])

    def test_bench_bin_nonzero_exit_and_golden_regression(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vj208-gold-") as td:
            tmp = Path(td)
            failing = write_executable(tmp / "fail.sh", "#!/bin/sh\nexit 3\n")
            proc = run_harness("--bench-bin", str(failing), "--drm-root", str(tmp / "no_drm"), "--json")
            self.assertEqual(proc.returncode, 1)
            doc = json.loads(proc.stdout)
            self.assertFalse(doc["passed"])
            self.assertEqual(doc["bench_returncode"], 3)

            golden = tmp / "golden.json"
            golden.write_text(json.dumps({"bandwidth": {"gb_s": 5000.0}}), encoding="utf-8")
            proc_gold = run_harness("--mock", "--requests", "64", "--golden", str(golden), "--json")
            self.assertEqual(proc_gold.returncode, 1)
            gold_doc = json.loads(proc_gold.stdout)
            self.assertFalse(gold_doc["passed"])
            self.assertFalse(gold_doc["checks"]["golden_regression"]["passed"])

    def test_bench_failure_tail_kept_in_report(self) -> None:
        """A failing bench's stdout+stderr tail must reach the JSON report and the .txt."""
        with tempfile.TemporaryDirectory(prefix="vj208-tail-") as td:
            tmp = Path(td)
            bench = write_executable(
                tmp / "failing_bench.py",
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "assert sys.argv[1] == 'kfd-sdma', sys.argv\n"
                "print('{\"schema\": \"vj208_bench_v1\",')\n"
                "print('VJ208 bench FAIL: hipSetDevice failed', file=sys.stderr)\n"
                "sys.exit(1)\n",
            )
            json_out = tmp / "report.json"
            proc = run_harness("--bench-bin", str(bench), "--drm-root", str(tmp / "no_drm"),
                               "--json-out", str(json_out))
            self.assertEqual(proc.returncode, 1)
            doc = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(doc["verdict"], "FAIL")
            self.assertEqual(doc["bench_returncode"], 1)
            tail = doc["bench_output_tail"]
            self.assertTrue(any("hipSetDevice failed" in line for line in tail), tail)
            self.assertTrue(any(line.startswith("[stderr] ") for line in tail), tail)
            self.assertTrue(any(line.startswith("[stdout] ") for line in tail), tail)
            self.assertTrue(any("schema" in line for line in tail), tail)
            # The .txt path (stdout=verdict, stderr=FAIL reason + tail) keeps the text.
            self.assertIn("VJ-208 [kfd-sdma]: FAIL", proc.stdout)
            self.assertIn("hipSetDevice failed", proc.stderr)

    def test_bench_skip_exit_is_skip_not_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vj208-skip-") as td:
            tmp = Path(td)
            bench = write_executable(
                tmp / "skip_bench.py",
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "print('VJ208 bench SKIP: no KFD device', file=sys.stderr)\n"
                "sys.exit(77)\n",
            )
            json_out = tmp / "report.json"
            proc = run_harness("--bench-bin", str(bench), "--drm-root", str(tmp / "no_drm"),
                               "--json-out", str(json_out))
            self.assertEqual(proc.returncode, 77)
            doc = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(doc["verdict"], "SKIP")
            self.assertFalse(doc["passed"])
            self.assertTrue(any("no usable device" in f for f in doc["failures"]), doc["failures"])
            self.assertIn("no KFD device", proc.stderr)

    def test_usage_errors_return_exit_2(self) -> None:
        proc_missing = run_harness()
        self.assertEqual(proc_missing.returncode, 2)

        proc_bad_bin = run_harness("--bench-bin", "/nonexistent/vj208_bench_bin")
        self.assertEqual(proc_bad_bin.returncode, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
