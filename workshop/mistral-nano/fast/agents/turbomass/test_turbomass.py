#!/usr/bin/env python3
"""Positive and negative unit tests for turbomass_cli.py."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TMP_ROOT = ROOT / "tmp" / "unit_tests"
CLI_PATH = ROOT / "turbomass_cli.py"

sys.path.insert(0, str(ROOT))
from turbomass_cli import TraceValidationError, analyze_trace  # noqa: E402


def pack_record(
    step: int,
    layer: int,
    m: int,
    ids: list[list[int]] | np.ndarray,
    weights: list[list[float]] | np.ndarray,
) -> bytes:
    """Serialize one record in little-endian step, layer, M, M*10 ids, M*10 weights."""
    hdr = struct.pack("<III", step, layer, m)
    id_arr = np.asarray(ids, dtype="<u4")
    w_arr = np.asarray(weights, dtype="<f4")
    assert id_arr.shape == (m, 10)
    assert w_arr.shape == (m, 10)
    return hdr + id_arr.tobytes() + w_arr.tobytes()


class TestTurbomassCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        TMP_ROOT.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    def _write_trace(self, name: str, data: bytes) -> Path:
        p = TMP_ROOT / name
        p.write_bytes(data)
        return p

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["VJ_ALLOW_GPU"] = "0"
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        return subprocess.run(
            [sys.executable, "-B", str(CLI_PATH), *args],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def test_positive_non_monotone_and_exact_pruning(self) -> None:
        # M=4 synthetic trace where router rank order differs from weight order.
        # Row 0: weights sum to 1.0; sorted desc: [0.40, 0.25, 0.15, 0.10, 0.04, 0.02, 0.015, 0.01, 0.01, 0.005]
        # Cumulative tail mass dropped:
        #   k=6 -> 0.015+0.01+0.01+0.005 = 0.040
        #   k=7 -> 0.01+0.01+0.005 = 0.025
        #   k=8 -> 0.01+0.005 = 0.015
        #   k=9 -> 0.005
        # Row 1: flat weights [0.10]*10 -> tail(6)=0.4, tail(7)=0.3, tail(8)=0.2, tail(9)=0.1
        ids = [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [0, 1, 2, 3, 4, 10, 11, 12, 13, 14],
            [0, 1, 2, 3, 4, 15, 16, 17, 18, 19],
            [0, 1, 2, 3, 4, 20, 21, 22, 23, 24],
        ]
        # Deliberately put larger weights at higher rank indices on row 0
        w_peaked = [0.005, 0.015, 0.01, 0.04, 0.40, 0.25, 0.15, 0.10, 0.02, 0.01]
        w_flat = [0.10] * 10
        weights = [w_peaked, w_flat, w_flat, w_flat]

        trace_path = self._write_trace("valid_m4.bin", pack_record(0, 10, 4, ids, weights))
        out_json = TMP_ROOT / "valid_m4.json"
        proc = self._run_cli(
            str(trace_path),
            "--min-k",
            "6,7,8",
            "--thresholds",
            "0.05,0.20,1.0",
            "--group-size",
            "4",
            "--threads",
            "2",
            "--max-ram-mb",
            "2048",
            "--output",
            str(out_json),
            "--pretty",
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(out_json.read_text(encoding="utf-8"))

        self.assertEqual(data["input"]["records"], 1)
        self.assertEqual(data["input"]["total_tokens"], 4)
        self.assertEqual(data["baseline_k10"]["overall"]["edges"], 40)
        # Baseline unique experts: {0..24} = 25 unique experts!
        # Counts: experts 0..4 appear 4 times (1 item each = 5 items), experts 5..24 appear 1 time (20 items) -> 25 work-items
        self.assertEqual(data["baseline_k10"]["overall"]["unique_experts_total"], 25)
        self.assertEqual(data["baseline_k10"]["overall"]["work_items_total"], 25)

        sweeps = {(s["min_k"], s["tail_mass_threshold"]): s["overall"] for s in data["sweeps"]}
        # At min_k=6, tau=0.05: row 0 drops to k=6 (tail=0.04 <= 0.05), rows 1..3 stay at k=10 (tail=0.1 > 0.05)
        s_6_05 = sweeps[(6, 0.05)]
        self.assertEqual(s_6_05["kept_edges"], 36)
        self.assertEqual(s_6_05["k_histogram"], {"6": 1, "10": 3})
        self.assertAlmostEqual(s_6_05["dropped_mass_max"], 0.04, places=6)
        self.assertLess(s_6_05["renorm_sum_max_rel_err"], 1e-12)

        # At min_k=8, tau=0.20: row 0 gets k=8, rows 1..3 get k=8 (flat tail(8)=0.20 <= 0.20)
        s_8_20 = sweeps[(8, 0.20)]
        self.assertEqual(s_8_20["kept_edges"], 32)
        self.assertEqual(s_8_20["k_histogram"], {"8": 4})

        # At min_k=6, tau=1.0: all rows get k=6; row 0 keeps top-6 by weight (ids 4,5,6,7,3,8 -> 0,1,2,9 dropped!)
        # Rows 1..3 keep first 6 in stable order: [0,1,2,3,4,10], [0,1,2,3,4,15], [0,1,2,3,4,20]
        # Unique experts kept: {0,1,2,3,4,5,6,7,8,10,15,20} -> 12 unique experts!
        s_6_10 = sweeps[(6, 1.0)]
        self.assertEqual(s_6_10["kept_edges"], 24)
        self.assertEqual(s_6_10["unique_experts_total"], 12)
        self.assertEqual(s_6_10["work_items_total"], 12)

    def test_positive_group_size_4_vs_8(self) -> None:
        # 8 tokens all picking the exact same 10 experts -> each expert has count 8
        ids = [[e for e in range(10)] for _ in range(8)]
        w = [[float(10 - i) for i in range(10)] for _ in range(8)]
        p = self._write_trace("shared8.bin", pack_record(1, 10, 8, ids, w))
        res4 = analyze_trace(p, min_ks=[6], thresholds=[1.0], group_size=4)
        res8 = analyze_trace(p, min_ks=[6], thresholds=[1.0], group_size=8)
        self.assertEqual(res4["baseline_k10"]["overall"]["unique_experts_total"], 10)
        self.assertEqual(res4["baseline_k10"]["overall"]["work_items_total"], 20)  # 10 * ceil(8/4)
        self.assertEqual(res8["baseline_k10"]["overall"]["work_items_total"], 10)  # 10 * ceil(8/8)
        self.assertEqual(res4["sweeps"][0]["overall"]["work_items_total"], 12)  # 6 * 2
        self.assertEqual(res8["sweeps"][0]["overall"]["work_items_total"], 6)   # 6 * 1

    # ---------------- Negative unit tests ----------------

    def test_negative_missing_file(self) -> None:
        proc = self._run_cli(str(TMP_ROOT / "does_not_exist.bin"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("does not exist", proc.stderr)

    def test_negative_empty_file(self) -> None:
        p = self._write_trace("empty.bin", b"")
        proc = self._run_cli(str(p))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("empty", proc.stderr)

    def test_negative_truncated_header(self) -> None:
        p = self._write_trace("trunc_hdr.bin", b"\x00\x01\x02\x03\x04")
        with self.assertRaisesRegex(TraceValidationError, "smaller than 12-byte header"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_trailing_partial_header(self) -> None:
        ids = [[e for e in range(10)]]
        w = [[1.0] * 10]
        p = self._write_trace("trail.bin", pack_record(0, 10, 1, ids, w) + b"\x01\x02\x03")
        with self.assertRaisesRegex(TraceValidationError, "truncated header"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_zero_m(self) -> None:
        p = self._write_trace("zero_m.bin", struct.pack("<III", 0, 10, 0))
        with self.assertRaisesRegex(TraceValidationError, "invalid M=0"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_truncated_payload(self) -> None:
        ids = [[e for e in range(10)] for _ in range(2)]
        w = [[1.0] * 10 for _ in range(2)]
        blob = pack_record(0, 10, 2, ids, w)[:-4]
        p = self._write_trace("trunc_payload.bin", blob)
        with self.assertRaisesRegex(TraceValidationError, "truncated payload"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_expert_id_out_of_range(self) -> None:
        ids = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 512]]
        w = [[1.0] * 10]
        p = self._write_trace("bad_id.bin", pack_record(0, 10, 1, ids, w))
        with self.assertRaisesRegex(TraceValidationError, "out-of-range expert id 512"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_duplicate_expert_id_in_row(self) -> None:
        ids = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 8]]
        w = [[1.0] * 10]
        p = self._write_trace("dup_id.bin", pack_record(0, 10, 1, ids, w))
        with self.assertRaisesRegex(TraceValidationError, "duplicate expert id within token row"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_nan_weight(self) -> None:
        ids = [[e for e in range(10)]]
        w = [[1.0] * 9 + [math.nan]]
        p = self._write_trace("nan_w.bin", pack_record(0, 10, 1, ids, w))
        with self.assertRaisesRegex(TraceValidationError, "non-finite weight"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_inf_weight(self) -> None:
        ids = [[e for e in range(10)]]
        w = [[1.0] * 9 + [math.inf]]
        p = self._write_trace("inf_w.bin", pack_record(0, 10, 1, ids, w))
        with self.assertRaisesRegex(TraceValidationError, "non-finite weight"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_negative_weight(self) -> None:
        ids = [[e for e in range(10)]]
        w = [[1.0] * 9 + [-0.01]]
        p = self._write_trace("neg_w.bin", pack_record(0, 10, 1, ids, w))
        with self.assertRaisesRegex(TraceValidationError, "negative weight"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_zero_sum_weights(self) -> None:
        ids = [[e for e in range(10)]]
        w = [[0.0] * 10]
        p = self._write_trace("zero_sum.bin", pack_record(0, 10, 1, ids, w))
        with self.assertRaisesRegex(TraceValidationError, "non-positive row weight sum"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_duplicate_step_layer(self) -> None:
        ids = [[e for e in range(10)]]
        w = [[1.0] * 10]
        blob = pack_record(5, 10, 1, ids, w) + pack_record(5, 10, 1, ids, w)
        p = self._write_trace("dup_key.bin", blob)
        with self.assertRaisesRegex(TraceValidationError, r"duplicate \(step=5, layer=10\)"):
            analyze_trace(p, min_ks=[6], thresholds=[0.1])

    def test_negative_cli_bad_args(self) -> None:
        ids = [[e for e in range(10)]]
        w = [[1.0] * 10]
        p = self._write_trace("ok.bin", pack_record(0, 10, 1, ids, w))
        for bad_args in (
            ["--min-k", "11"],
            ["--min-k", "0"],
            ["--thresholds", "-0.1"],
            ["--thresholds", "1.5"],
            ["--group-size", "0"],
        ):
            proc = self._run_cli(str(p), *bad_args)
            self.assertNotEqual(proc.returncode, 0, msg=f"expected failure for {bad_args}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
