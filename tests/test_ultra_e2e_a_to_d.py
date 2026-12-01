#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/ultra_e2e_a_to_d.py (CPU-only, zero GPU/KFD usage)."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import tempfile
import threading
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


class TestUltraE2E30MinDag(unittest.TestCase):
    def test_30min_dag_dry_run_cli_and_schedule(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_dag_dry_") as td:
            out_dir = Path(td) / "dag_dry_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--profile",
                    "30min-dag",
                    "--cards",
                    "0,1,2",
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
            rep = json.loads(proc.stdout)
            self.assertEqual(rep["profile"], "30min-dag")
            self.assertEqual(rep["mode"], "dry-run")
            self.assertEqual(set(rep["resource_pool"]), {"cpu", "card0", "card1", "card2"})
            self.assertEqual(rep["scorecard"]["full_model_loads"], 2)
            self.assertEqual(rep["scorecard"]["max_full_model_loads"], 2)
            self.assertEqual(rep["scorecard"]["critical_path_est_s"], 1620)  # 27 min

            node_ids = {n["id"] for n in rep["steps"]}
            self.assertEqual(
                node_ids,
                {
                    "preflight_build",
                    "micro_a_smoke",
                    "micro_b_ir_vk",
                    "micro_c_spec_moe",
                    "cpu_ctest_bg",
                    "vj213_soak_card1",
                    "tp2_load_once_ab",
                    "cpu_san_bg",
                    "tp3_load_once_cd",
                    "bundle_scorecard",
                },
            )
            ok, errs = ultra.verify_proof_bundle(out_dir / "proof-bundle")
            self.assertTrue(ok, msg=f"proof bundle errors: {errs}")

    def test_two_load_ceiling_and_dag_validation(self) -> None:
        pool = ultra.build_resource_pool([0, 1, 2])
        base_nodes = list(ultra.build_30min_dag_nodes([0, 1, 2]))
        val = ultra.validate_dag(base_nodes, pool)
        self.assertTrue(val["ok"])
        self.assertEqual(val["full_model_loads"], 2)

        # Adding a 3rd 48-layer full model load must fail hard ceiling validation
        extra_load = ultra.DagNode(
            id="extra_48l_load",
            phase="D",
            resources=("card0", "card1", "card2"),
            deps=("tp3_load_once_cd",),
            perf_sensitive=True,
            full_model_loads=1,
            est_s=300,
            cmd=("echo", "extra"),
        )
        with self.assertRaises(ValueError) as ctx:
            ultra.validate_dag(base_nodes + [extra_load], pool)
        self.assertIn("ceiling", str(ctx.exception))

        # Cycle detection
        cyc_a = ultra.DagNode(
            id="cyc_a", phase="A", resources=("cpu",), deps=("cyc_b",),
            perf_sensitive=False, est_s=10, cmd=("echo", "a"),
        )
        cyc_b = ultra.DagNode(
            id="cyc_b", phase="A", resources=("cpu",), deps=("cyc_a",),
            perf_sensitive=False, est_s=10, cmd=("echo", "b"),
        )
        with self.assertRaises(ValueError):
            ultra.validate_dag([cyc_a, cyc_b], pool)

        # Unknown resource rejected
        bad_res = ultra.DagNode(
            id="bad_card", phase="A", resources=("card9",), deps=(),
            perf_sensitive=False, est_s=10, cmd=("echo", "bad"),
        )
        with self.assertRaises(ValueError):
            ultra.validate_dag([bad_res], pool)

    def test_dag_dependency_ordering_and_resource_lock_non_overlap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_dag_sched_") as td:
            root = Path(td)
            intervals_lock = threading.Lock()
            intervals: dict[str, tuple[float, float]] = {}

            def timed_runner(
                node: ultra.DagNode,
                _node_out: Path,
                _ctrl: ultra.BackgroundCpuPauseController,
            ) -> dict:
                t0 = time.monotonic()
                # Sleep long enough to prove real parallel overlap across card0/card1/card2/cpu
                time.sleep(0.06)
                t1 = time.monotonic()
                with intervals_lock:
                    intervals[node.id] = (t0, t1)
                return {"exit_code": 0, "error": None}

            nodes = ultra.build_30min_dag_nodes([0, 1, 2])
            rc, rep = ultra.run_dag_orchestrator(
                cards=[0, 1, 2],
                nodes=nodes,
                out_dir=root / "sched_out",
                node_runner=timed_runner,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(rep["summary"]["passed_count"], len(nodes))

            # 1. Dependency ordering: every dep finished before its dependent started
            for node in nodes:
                n_start, _ = intervals[node.id]
                for dep in node.deps:
                    _, d_end = intervals[dep]
                    self.assertLessEqual(
                        d_end,
                        n_start + 1e-4,
                        f"dependency violation: {dep} ended at {d_end} after {node.id} started at {n_start}",
                    )

            # 2. Parallel overlap on card0, card1, card2 in Wave 1
            w1_ids = ("micro_a_smoke", "micro_b_ir_vk", "micro_c_spec_moe")
            latest_w1_start = max(intervals[nid][0] for nid in w1_ids)
            earliest_w1_end = min(intervals[nid][1] for nid in w1_ids)
            self.assertLess(
                latest_w1_start,
                earliest_w1_end,
                f"expected card0/card1/card2 Wave 1 nodes to overlap: { {k: intervals[k] for k in w1_ids} }",
            )

            # 3. Wave 2 overlap between card1 thermal soak and card0+card2 TP=2 session
            s_soak, e_soak = intervals["vj213_soak_card1"]
            s_tp2, e_tp2 = intervals["tp2_load_once_ab"]
            self.assertLess(
                max(s_soak, s_tp2),
                min(e_soak, e_tp2),
                "expected vj213_soak_card1 (card1) and tp2_load_once_ab (card0,card2) to overlap",
            )

            # 4. Strict non-overlap for any pair of nodes sharing a resource
            for i, n1 in enumerate(nodes):
                for n2 in nodes[i + 1 :]:
                    shared = set(n1.resources) & set(n2.resources)
                    if not shared:
                        continue
                    s1, e1 = intervals[n1.id]
                    s2, e2 = intervals[n2.id]
                    disjoint = (e1 <= s2 + 1e-4) or (e2 <= s1 + 1e-4)
                    self.assertTrue(
                        disjoint,
                        f"resource lock violation on {shared}: {n1.id}=({s1},{e1}) vs {n2.id}=({s2},{e2})",
                    )

    def test_sigstop_sigcont_perf_window_and_guaranteed_resume_on_exception(self) -> None:
        recorded_signals: list[tuple[int, int]] = []

        def fake_kill(pid: int, sig: int) -> None:
            recorded_signals.append((pid, sig))

        ctrl = ultra.BackgroundCpuPauseController(signal_fn=fake_kill)
        ctrl.register_cpu_worker("cpu_san_bg", 424242)

        # Normal perf window: SIGSTOP on enter, SIGCONT on exit
        with ctrl.perf_window("tp2_load_once_ab"):
            self.assertIn(424242, ctrl.paused_pids)
            self.assertEqual(recorded_signals, [(424242, int(signal.SIGSTOP))])
        self.assertEqual(ctrl.paused_pids, set())
        self.assertEqual(
            recorded_signals,
            [(424242, int(signal.SIGSTOP)), (424242, int(signal.SIGCONT))],
        )

        # Exception inside perf window: SIGCONT MUST still be sent
        recorded_signals.clear()
        with self.assertRaises(RuntimeError):
            with ctrl.perf_window("tp3_load_once_cd"):
                self.assertIn(424242, ctrl.paused_pids)
                raise RuntimeError("simulated perf node crash")
        self.assertEqual(ctrl.paused_pids, set())
        self.assertEqual(
            recorded_signals,
            [(424242, int(signal.SIGSTOP)), (424242, int(signal.SIGCONT))],
        )

        # End-to-end scheduler integration with concurrent background CPU worker + failing perf node
        recorded_signals.clear()
        bg_started = threading.Event()
        perf_done = threading.Event()

        def integrated_runner(
            node: ultra.DagNode,
            _node_out: Path,
            c: ultra.BackgroundCpuPauseController,
        ) -> dict:
            if node.id == "bg_cpu":
                c.register_cpu_worker(node.id, 99001)
                bg_started.set()
                try:
                    perf_done.wait(timeout=2.0)
                    return {"exit_code": 0, "error": None}
                finally:
                    c.unregister_cpu_worker(node.id)
            else:
                bg_started.wait(timeout=2.0)
                try:
                    raise RuntimeError("perf node boom")
                finally:
                    perf_done.set()

        test_nodes = (
            ultra.DagNode(
                id="bg_cpu", phase="C", resources=("cpu",), deps=(),
                perf_sensitive=False, est_s=10, cmd=("echo", "bg"),
            ),
            ultra.DagNode(
                id="perf_gpu", phase="B", resources=("card0", "card2"), deps=(),
                perf_sensitive=True, full_model_loads=1, est_s=10, cmd=("echo", "perf"),
            ),
        )
        with tempfile.TemporaryDirectory(prefix="ultra_sig_") as td:
            ctrl2 = ultra.BackgroundCpuPauseController(signal_fn=fake_kill)
            rc, _ = ultra.run_dag_orchestrator(
                cards=[0, 1, 2],
                nodes=test_nodes,
                out_dir=Path(td) / "out",
                pause_controller=ctrl2,
                node_runner=integrated_runner,
                continue_on_error=True,
            )
            self.assertEqual(rc, 1)
            self.assertEqual(ctrl2.paused_pids, set())
            sigs_for_bg = [sig for pid, sig in recorded_signals if pid == 99001]
            self.assertIn(int(signal.SIGSTOP), sigs_for_bg)
            self.assertIn(int(signal.SIGCONT), sigs_for_bg)
            self.assertEqual(sigs_for_bg[-1], int(signal.SIGCONT))

    def test_30min_dag_resume_skips_passed_and_reruns_failed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_dag_resume_") as td:
            root = Path(td)
            state_dir = root / "dag_state"
            out_fail = root / "run_fail"
            out_resume = root / "run_resume"

            # Run 1: inject failure on tp2_load_once_ab
            proc1 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--profile",
                    "30min-dag",
                    "--cards",
                    "0,1,2",
                    "--resume",
                    str(state_dir),
                    "--mock-rig",
                    "--mock-step-delay",
                    "0.002",
                    "--fail-step",
                    "tp2_load_once_ab",
                    "--out-dir",
                    str(out_fail),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 1, msg=proc1.stdout + proc1.stderr)
            ckpt_file = state_dir / "dag_checkpoint.json"
            self.assertTrue(ckpt_file.is_file())
            ckpt_data = json.loads(ckpt_file.read_text(encoding="utf-8"))
            passed_before = list(ckpt_data["passed_nodes"])
            self.assertIn("preflight_build", passed_before)
            self.assertIn("micro_a_smoke", passed_before)
            self.assertIn("micro_c_spec_moe", passed_before)
            self.assertNotIn("tp2_load_once_ab", passed_before)
            self.assertIn("tp2_load_once_ab", ckpt_data["failed_nodes"])
            self.assertNotIn("tp3_load_once_cd", passed_before)

            # Run 2: --resume <state_dir> without --fail-step skips passed nodes and re-runs failed
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--profile",
                    "30min-dag",
                    "--cards",
                    "0,1,2",
                    "--resume",
                    str(state_dir),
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
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
            rep2 = json.loads(proc2.stdout)
            self.assertTrue(rep2["summary"]["ok"])
            self.assertTrue(rep2["resumed"])
            self.assertEqual(rep2["summary"]["checkpoint_skipped_count"], len(passed_before))

            by_id = {n["id"]: n for n in rep2["steps"]}
            for nid in passed_before:
                self.assertEqual(by_id[nid]["status"], "skipped")
                self.assertEqual(by_id[nid]["skip_kind"], "checkpoint_passed")
            self.assertEqual(by_id["tp2_load_once_ab"]["status"], "passed")
            self.assertEqual(by_id["tp3_load_once_cd"]["status"], "passed")
            self.assertEqual(by_id["bundle_scorecard"]["status"], "passed")

    def test_proof_bundle_scorecard_and_sha256sums_verification(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ultra_bundle_") as td:
            out_dir = Path(td) / "bundle_out"
            rc, rep = ultra.run_dag_orchestrator(
                cards=[0, 1, 2],
                mock_rig=True,
                out_dir=out_dir,
                mock_step_delay_s=0.002,
            )
            self.assertEqual(rc, 0)
            bundle_dir = out_dir / "proof-bundle"
            scorecard_path = bundle_dir / "scorecard.json"
            sums_path = bundle_dir / "SHA256SUMS"
            self.assertTrue(scorecard_path.is_file())
            self.assertTrue(sums_path.is_file())

            ok, errs = ultra.verify_proof_bundle(bundle_dir)
            self.assertTrue(ok, msg=f"unexpected proof bundle verification errors: {errs}")

            sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
            self.assertEqual(sc["schema"], ultra.SCORECARD_SCHEMA)
            self.assertTrue(sc["ok"])
            self.assertEqual(set(sc["phases"].keys()), {"A", "B", "C", "D"})
            for ph in ("A", "B", "C", "D"):
                self.assertEqual(sc["phases"][ph]["status"], "pass")
                self.assertGreater(sc["phases"][ph]["passed"], 0)
            self.assertEqual(set(sc["resource_utilization"].keys()), {"cpu", "card0", "card1", "card2"})
            self.assertGreater(sc["wall_clock_s"], 0.0)

            # Tampering with scorecard.json must fail SHA256SUMS verification
            scorecard_path.write_text(scorecard_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            ok_tampered, tamper_errs = ultra.verify_proof_bundle(bundle_dir)
            self.assertFalse(ok_tampered)
            self.assertTrue(any("SHA-256 mismatch" in e for e in tamper_errs), tamper_errs)


if __name__ == "__main__":
    unittest.main()
