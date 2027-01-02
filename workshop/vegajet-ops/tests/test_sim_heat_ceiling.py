"""Unit tests for repaired irongate/sim, ceiling.py, and unified VrMem1 heat_guard.py."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

OPS_DIR = Path(__file__).resolve().parents[1]
SIM_DIR = Path("/srv/dev/projects/irongate/sim")
sys.path.insert(0, str(OPS_DIR))
sys.path.insert(0, str(SIM_DIR))

import ceiling  # noqa: E402
import heat_guard  # noqa: E402


class TestSimHeatCeiling(unittest.TestCase):
    def test_irongate_sim_cases_and_calib_no_tmp_dependency(self):
        import calib
        import cases

        loaded = cases.load()
        self.assertGreater(len(loaded), 50)
        cal_cases = calib.cases()
        self.assertGreater(len(cal_cases), 50)
        # Every returned trace path must exist on disk.
        for _, _, _, _, paths in loaded[:20]:
            for p in paths:
                self.assertTrue(os.path.isfile(p), f"missing trace {p}")

    def test_ceiling_ablation_go_and_stop(self):
        go = ceiling.evaluate_ceiling(base_ms=12.4, stub_ms=11.7, min_gain_ms=0.5)
        self.assertEqual(go["verdict"], "GO")
        self.assertAlmostEqual(go["ceiling_gain_ms"], 0.7, places=3)

        stop = ceiling.evaluate_ceiling(base_ms=12.4, stub_ms=12.2, min_gain_ms=0.5, knee_ms=0.35)
        self.assertEqual(stop["verdict"], "STOP_DIMINISHING_RETURNS")

        roof = ceiling.evaluate_ceiling(bytes_read=128 * 1024 * 1024, bw_gbs=2520.0, measured_ms=0.12, layers=40)
        self.assertEqual(roof["verdict"], "GO")
        self.assertGreater(roof["ceiling_gain_ms"], 2.0)

    def test_heat_guard_vrmem1_pause_resume_stop_and_safety_refusal(self):
        lim = heat_guard.GuardLimits()
        lim.validate()
        with self.assertRaises(ValueError):
            heat_guard.GuardLimits(vrmem1_stop=129).validate()
        with self.assertRaises(ValueError):
            heat_guard.GuardLimits(mem_stop=75).validate()

        # Normal cool state
        tel_cool = {
            "mem_c": [42, 44, 45], "max_mem_c": 45,
            "junction_c": [50, 52, 53], "max_junction_c": 53,
            "vrmem1": {"raw": 115, "age_sec": 1.0, "fresh": True, "error": None},
        }
        st = heat_guard.evaluate_state(tel_cool, lim)
        self.assertTrue(st["cool_to_start"])
        self.assertFalse(st["paused"])
        self.assertFalse(st["hard_stop"])

        # Card 48 VrMem1 hits pause threshold (122) while HBM still looks fine (68 C)
        tel_vr_pause = {
            "mem_c": [65, 66, 68], "max_mem_c": 68,
            "junction_c": [75, 76, 78], "max_junction_c": 78,
            "vrmem1": {"raw": 123, "age_sec": 0.5, "fresh": True, "error": None},
        }
        st_p = heat_guard.evaluate_state(tel_vr_pause, lim)
        self.assertTrue(st_p["paused"])
        self.assertFalse(st_p["hard_stop"])
        self.assertTrue(any("vrmem1=" in r for r in st_p["pause_reasons"]))

        # Hysteresis: stays paused at 119, resumes at 116
        tel_vr_mid = {**tel_vr_pause, "max_mem_c": 60, "max_junction_c": 70, "vrmem1": {"raw": 119, "age_sec": 1.0, "fresh": True, "error": None}}
        self.assertTrue(heat_guard.evaluate_state(tel_vr_mid, lim, currently_paused=True)["paused"])
        tel_vr_ok = {**tel_vr_mid, "vrmem1": {"raw": 116, "age_sec": 1.0, "fresh": True, "error": None}}
        self.assertFalse(heat_guard.evaluate_state(tel_vr_ok, lim, currently_paused=True)["paused"])

        # Hard stop at VrMem1 >= 126
        tel_vr_stop = {**tel_vr_pause, "vrmem1": {"raw": 126, "age_sec": 0.5, "fresh": True, "error": None}}
        st_s = heat_guard.evaluate_state(tel_vr_stop, lim)
        self.assertTrue(st_s["hard_stop"])

        # Reading real file format `<raw> <epoch>`
        with tempfile.TemporaryDirectory() as td:
            vf = Path(td) / "vrmem1"
            vf.write_text(f"118 {int(time.time())}\n", encoding="utf-8")
            vr = heat_guard.read_vrmem1(str(vf))
            self.assertEqual(vr["raw"], 118)
            self.assertTrue(vr["fresh"])


if __name__ == "__main__":
    unittest.main()
