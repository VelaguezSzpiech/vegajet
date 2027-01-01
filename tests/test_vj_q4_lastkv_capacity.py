# SPDX-License-Identifier: AGPL-3.0-only
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/q4/lastkv_capacity.py"
spec = importlib.util.spec_from_file_location("lastkv_capacity", TOOL)
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)


class Capacity(unittest.TestCase):
    def test_exact_linear_growth(self):
        for rank, expected in [(0, 2*404+404+11*33), (1, 10*33), (2, 2*404+404+11*33)]:
            a = cap.model(16, 250000, rank, "lastkv")
            b = cap.model(16, 500000, rank, "lastkv")
            self.assertEqual(sum(b.values())-sum(a.values()), 16*250000*expected)
            self.assertEqual(a["consumer_windows"], b["consumer_windows"])

    def test_baseline_and_indexes(self):
        raw = cap.model(1, 250000, 0, "stock")
        self.assertEqual(raw["trunk_historical_kv"], 250000*10*404)
        for rank in range(3):
            old = cap.model(1, 250000, rank, "stock")
            new = cap.model(1, 250000, rank, "lastkv")
            for key in ["mtp_kv","pooled_indexes","gdn_and_pending","ple_history","raw_index_rings"]:
                self.assertEqual(old[key], new[key])
            self.assertGreater(new["pooled_indexes"], 0)

    def test_no_draft_is_explicit(self):
        for rank in range(3):
            no = cap.model(1, 250001, rank, "lastkv", mtp=False)
            self.assertEqual(no["pooled_indexes"], 62501 * 132 * 10)
            self.assertEqual(no["mtp_kv"], 0)
            self.assertGreater(no["gdn_and_pending"], 0)

    def test_verdict_not_hardware_pass(self):
        cmd = [sys.executable, str(TOOL), "--ctx", "250000"]
        r = json.loads(subprocess.check_output(cmd))
        self.assertEqual(r["cases"][1]["arithmetic_verdict"], "headroom_before_unmodeled_allocations")
        r = json.loads(subprocess.check_output(cmd+["--other-bytes",str(31*cap.GIB),"0","0"]))
        self.assertEqual(r["cases"][1]["arithmetic_verdict"], "over_budget")

    def test_invalid_args(self):
        for c in (0, 1048577):
            with self.assertRaises(ValueError):
                cap.model(16,c,0,"lastkv")
