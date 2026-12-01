#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/ultra_e2e_a_to_d.py (CPU-only, zero GPU/KFD usage)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPT_PATH = TOOLS_DIR / "ultra_e2e_a_to_d.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import state_ledger  # noqa: E402
import ultra_e2e_a_to_d as ultra  # noqa: E402


class TestUltraE2EAtoD(unittest.TestCase):
    def test_cli_self_test(self) -> None:
        proc = subprocess.run(
            [str(SCRIPT_PATH), "--self-test"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("PASS", proc.stdout)

    def test_dry_run_a_to_d_plan_and_stage_filtering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_dry_") as td:
            out_dir = Path(td) / "dry_out"
            ckpt = Path(td) / "should_not_exist.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--from-stage",
                    "A",
                    "--to-stage",
                    "D",
                    "--parallel-cards",
                    "0,1,2",
                    "--checkpoint",
                    str(ckpt),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertFalse(ckpt.exists(), "--dry-run must not create/mutate checkpoint")

            report = json.loads(proc.stdout)
            self.assertEqual(report["schema"], ultra.REPORT_SCHEMA)
            self.assertEqual(report["mode"], "dry-run")
            self.assertEqual(set(report["summary"]["stages"].keys()), {"A", "B", "C", "D"})
            self.assertEqual(report["summary"]["stages"]["A"]["release_tag"], "v0.1.3")
            self.assertEqual(report["summary"]["stages"]["B"]["release_tag"], "v0.2.0")
            self.assertEqual(report["summary"]["stages"]["C"]["release_tag"], "v0.3.0")
            self.assertEqual(report["summary"]["stages"]["D"]["release_tag"], "v1.0-rc")
            self.assertGreater(report["summary"]["dry_run_count"], 10)
            self.assertEqual(report["summary"]["failed_count"], 0)
            self.assertTrue((out_dir / "ultra_triage_report.json").is_file())
            self.assertTrue((out_dir / "ultra_triage_report.md").is_file())

            # Partial stage range B->C
            out_bc = Path(td) / "bc_out"
            rc_bc, rep_bc = ultra.run_orchestrator(
                from_stage="B",
                to_stage="C",
                parallel_cards=[0, 1, 2],
                dry_run=True,
                out_dir=out_bc,
            )
            self.assertEqual(rc_bc, 0)
            self.assertEqual(list(rep_bc["summary"]["stages"].keys()), ["B", "C"])

            # Invalid stage range C->A
            with self.assertRaises(ValueError):
                ultra.run_orchestrator(from_stage="C", to_stage="A", dry_run=True, out_dir=out_bc)

    def test_blocked_hw_and_win_auto_skipping(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_ledger_") as td:
            root = Path(td)
            rc, rep = ultra.run_orchestrator(
                from_stage="A",
                to_stage="D",
                parallel_cards=[0, 1, 2],
                mock_rig=True,
                out_dir=root / "default_ledger",
                mock_step_delay_s=0.0,
            )
            self.assertEqual(rc, 0)
            by_id = {s["id"]: s for s in rep["steps"]}

            # Stage B blocked:win
            self.assertEqual(by_id["B-VJ-216-win-client"]["status"], "skipped")
            self.assertEqual(by_id["B-VJ-216-win-client"]["skip_kind"], "blocked_ledger")
            self.assertIn("blocked:win", by_id["B-VJ-216-win-client"]["skip_reason"])

            # Stage C blocked:hw
            for step_id in ("C-VJ-301-xgmi", "C-VJ-307-mi100", "C-VJ-310-win-radeon7", "C-VJ-311-2box-pp", "C-VJ-312-gfx900"):
                self.assertEqual(by_id[step_id]["status"], "skipped")
                self.assertEqual(by_id[step_id]["skip_kind"], "blocked_ledger")
                self.assertIn("blocked:hw", by_id[step_id]["skip_reason"])

            # Stage D blocked:hw (single-node excludes VJ-401, VJ-402)
            for step_id in ("D-VJ-401-roce-ar", "D-VJ-402-disagg-kv"):
                self.assertEqual(by_id[step_id]["status"], "skipped")
                self.assertEqual(by_id[step_id]["skip_kind"], "blocked_ledger")
                self.assertIn("blocked:hw", by_id[step_id]["skip_reason"])

            # Runnable Stage D steps still pass
            self.assertEqual(by_id["D-VJ-400-streaming-ddr"]["status"], "passed")
            self.assertEqual(by_id["D-VJ-403-kfd-cabi"]["status"], "passed")

            # Custom ledger marking VJ-309 blocked:hw + --exclude-unwired
            custom_ledger = state_ledger.default_ledger()
            state_ledger.set_ticket(custom_ledger, "VJ-309", ["blocked:hw"], "Vulkan rig test disabled")
            ledger_file = root / "custom_ledger.json"
            state_ledger.save_ledger(custom_ledger, ledger_file)

            rc_c, rep_c = ultra.run_orchestrator(
                from_stage="C",
                to_stage="D",
                mock_rig=True,
                out_dir=root / "custom_run",
                ledger_path=ledger_file,
                exclude_unwired=True,
                mock_step_delay_s=0.0,
            )
            self.assertEqual(rc_c, 0)
            c_by_id = {s["id"]: s for s in rep_c["steps"]}
            self.assertEqual(c_by_id["C-VJ-309-vulkan"]["status"], "skipped")
            self.assertIn("blocked:hw", c_by_id["C-VJ-309-vulkan"]["skip_reason"])
            self.assertEqual(c_by_id["C-VJ-304-sub4"]["status"], "skipped")
            self.assertIn("unwired", c_by_id["C-VJ-304-sub4"]["skip_reason"])

    def test_mock_rig_parallel_cards_concurrent_execution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_parallel_") as td:
            out_dir = Path(td) / "parallel_out"
            t0 = time.monotonic()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--from-stage",
                    "C",
                    "--to-stage",
                    "C",
                    "--parallel-cards",
                    "0,1,2",
                    "--mock-rig",
                    "--mock-step-delay",
                    "0.05",
                    "--out-dir",
                    str(out_dir),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            wall_s = time.monotonic() - t0
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rep = json.loads(proc.stdout)

            runnable_c = [s for s in rep["steps"] if s["status"] == "passed"]
            self.assertEqual(len(runnable_c), 5)
            # 5 steps * 0.05s = 0.25s serially; on 3 parallel cards it takes ~2 waves (~0.10s + startup)
            sum_step_s = sum(s["elapsed_s"] for s in runnable_c)
            self.assertGreaterEqual(sum_step_s, 0.20)
            self.assertLess(
                rep["summary"]["total_elapsed_s"],
                sum_step_s * 0.85,
                f"expected parallel speedup: total={rep['summary']['total_elapsed_s']}s vs sum={sum_step_s}s",
            )
            # Every card in {0, 1, 2} should be utilized by 1-card Fast Tier steps
            used_cards = {c for s in runnable_c for c in s["assigned_cards"]}
            self.assertEqual(used_cards, {0, 1, 2})
            # Check worker thread names indicate ThreadPoolExecutor usage
            thread_names = {s["thread_name"] for s in runnable_c}
            self.assertTrue(any(name.startswith("ultra-card") for name in thread_names), thread_names)
            self.assertLess(wall_s, 10.0)

    def test_fail_step_checkpoint_and_resume_with_triage_reports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_resume_") as td:
            root = Path(td)
            ckpt = root / "ultra_checkpoint.json"
            out_fail = root / "fail_run"

            # Run 1: inject failure at Stage B heavy step B-VJ-208-cold-offload
            proc_fail = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--from-stage",
                    "A",
                    "--to-stage",
                    "D",
                    "--checkpoint",
                    str(ckpt),
                    "--parallel-cards",
                    "0,1,2",
                    "--mock-rig",
                    "--mock-step-delay",
                    "0.002",
                    "--fail-step",
                    "B-VJ-208-cold-offload",
                    "--out-dir",
                    str(out_fail),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_fail.returncode, 1, msg=proc_fail.stdout + proc_fail.stderr)
            self.assertTrue(ckpt.is_file())

            ckpt_data = json.loads(ckpt.read_text(encoding="utf-8"))
            passed_before = list(ckpt_data["passed_steps"])
            self.assertIn("A-cpu-fast-gate", passed_before)
            self.assertIn("A-VJ-107-aql-soak", passed_before)
            self.assertIn("B-VJ-204-205-ir-replay", passed_before)
            self.assertNotIn("B-VJ-208-cold-offload", passed_before)
            self.assertEqual(ckpt_data["last_failed_step"], "B-VJ-208-cold-offload")
            # Stage C/D must not have run after Stage B abort
            self.assertFalse(any(sid.startswith("C-") or sid.startswith("D-") for sid in passed_before))

            # Verify triage JSON and MD for failed run
            triage_json = json.loads((out_fail / "ultra_triage_report.json").read_text(encoding="utf-8"))
            triage_md = (out_fail / "ultra_triage_report.md").read_text(encoding="utf-8")
            self.assertFalse(triage_json["summary"]["ok"])
            self.assertEqual(triage_json["summary"]["failed_count"], 1)
            self.assertEqual(len(triage_json["failures"]), 1)
            failure = triage_json["failures"][0]
            self.assertEqual(failure["step_id"], "B-VJ-208-cold-offload")
            self.assertEqual(failure["fix_lane"], "lane/infra/structural-speedups")
            self.assertIn("--resume", failure["resume_cmd"])
            self.assertIn("B-VJ-208-cold-offload", triage_md)
            self.assertIn("lane/infra/structural-speedups", triage_md)
            self.assertIn("## Failure Triage & Fix-Lane Hints", triage_md)

            # Run 2: --resume without --fail-step skips all already-passed steps and finishes C & D
            out_resume = root / "resume_run"
            proc_res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--from-stage",
                    "A",
                    "--to-stage",
                    "D",
                    "--checkpoint",
                    str(ckpt),
                    "--resume",
                    "--parallel-cards",
                    "0,1,2",
                    "--mock-rig",
                    "--mock-step-delay",
                    "0.002",
                    "--out-dir",
                    str(out_resume),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_res.returncode, 0, msg=proc_res.stderr)
            res_rep = json.loads(proc_res.stdout)
            self.assertTrue(res_rep["summary"]["ok"])
            self.assertTrue(res_rep["resumed"])
            self.assertEqual(res_rep["summary"]["checkpoint_skipped_count"], len(passed_before))

            res_by_id = {s["id"]: s for s in res_rep["steps"]}
            for already_green in passed_before:
                self.assertEqual(res_by_id[already_green]["status"], "skipped")
                self.assertEqual(res_by_id[already_green]["skip_kind"], "checkpoint_passed")
            self.assertEqual(res_by_id["B-VJ-208-cold-offload"]["status"], "passed")
            self.assertEqual(res_by_id["C-VJ-309-vulkan"]["status"], "passed")
            self.assertEqual(res_by_id["D-VJ-403-kfd-cabi"]["status"], "passed")

            res_md = (out_resume / "ultra_triage_report.md").read_text(encoding="utf-8")
            self.assertIn("(PASS)", res_md)
            self.assertIn("None (no failed steps).", res_md)

    def test_continue_on_error_records_all_failures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_coe_") as td:
            root = Path(td)
            rc, rep = ultra.run_orchestrator(
                from_stage="A",
                to_stage="D",
                checkpoint_path=root / "ckpt.json",
                parallel_cards=[0, 1, 2],
                mock_rig=True,
                fail_steps=["B-VJ-212-hsaco-audit", "D-VJ-403-kfd-cabi"],
                continue_on_error=True,
                out_dir=root / "coe_out",
                mock_step_delay_s=0.0,
            )
            self.assertEqual(rc, 1)
            self.assertEqual(rep["summary"]["failed_count"], 2)
            failed_ids = [f["step_id"] for f in rep["failures"]]
            self.assertEqual(failed_ids, ["B-VJ-212-hsaco-audit", "D-VJ-403-kfd-cabi"])
            self.assertIn("D", rep["summary"]["stages"])
            self.assertGreater(rep["summary"]["passed_count"], 10)


if __name__ == "__main__":
    unittest.main()
