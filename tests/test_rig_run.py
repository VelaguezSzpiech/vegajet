# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/rig_run.py (CPU-only, never touches GPUs or /dev/kfd)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "rig_run.py"


def load_rig_run():
    spec = importlib.util.spec_from_file_location("rig_run", TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy()
    run_env["PYTHONDONTWRITEBYTECODE"] = "1"
    run_env.pop("VEGAJET_HW_PROFILE", None)
    if env:
        run_env.update(env)
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True,
        text=True,
        env=run_env,
        timeout=15,
    )


class TestRigRun(unittest.TestCase):
    def test_self_test_cli(self) -> None:
        proc = run_cli("--self-test")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["tool"], "rig_run")
        self.assertEqual(payload["status"], "SELF_TEST_PASS")

    def test_dry_run_writes_meta_and_status_log_without_executing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "out"
            status_log = tmp / "logs" / "status.jsonl"
            marker = tmp / "should_not_exist"
            hw = tmp / "hw_profile.json"
            hw.write_text('{"schema": 1}\n', encoding="utf-8")
            hw.chmod(0o444)

            proc = run_cli(
                "--cards", "0,1",
                "--tp", "2",
                "--max-sec", "120",
                "--out-dir", str(out_dir),
                "--hw-profile", str(hw),
                "--status-log", str(status_log),
                "--drm-root", str(tmp / "no_drm"),
                "--dry-run",
                "--cmd", sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('x')",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertFalse(marker.exists(), "dry-run must not execute command")

            meta_path = out_dir / "run_meta.json"
            self.assertTrue(meta_path.is_file())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

            required_keys = {
                "git_sha",
                "requested_tp",
                "requested_cards",
                "hw_profile",
                "command",
                "exit_code",
                "elapsed_sec",
                "ras_ue_delta",
                "ras_de_delta",
                "timestamp_utc",
                "dry_run",
            }
            self.assertTrue(required_keys.issubset(meta.keys()))
            self.assertEqual(meta["requested_tp"], 2)
            self.assertEqual(meta["requested_cards"], [0, 1])
            self.assertEqual(meta["effective_timeout_sec"], 105)
            self.assertTrue(meta["dry_run"])
            self.assertEqual(meta["exit_code"], 0)
            self.assertEqual(meta["ras_ue_delta"], 0)
            self.assertEqual(meta["ras_de_delta"], 0)
            self.assertFalse(meta["hw_profile_writable_warning"])

            lines = status_log.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            entry = json.loads(lines[0])
            self.assertEqual(entry["requested_tp"], 2)
            self.assertTrue(entry["dry_run"])

    def test_headroom_rejects_short_window(self) -> None:
        proc = run_cli("--max-sec", "15", "--cmd", sys.executable, "-c", "print(1)")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("headroom", proc.stderr)

    def test_timeout_enforced_before_window_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "out"
            proc = run_cli(
                "--max-sec", "2",
                "--headroom-sec", "1",
                "--out-dir", str(out_dir),
                "--drm-root", str(tmp / "no_drm"),
                "--cmd", sys.executable, "-c", "import time; time.sleep(10)",
            )
            self.assertEqual(proc.returncode, 124)
            meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["timed_out"])
            self.assertEqual(meta["exit_code"], 124)
            self.assertLess(meta["elapsed_sec"], 5.0)

    def test_hw_profile_propagated_and_writable_warned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "out"
            hw = tmp / "hw_profile.json"
            hw.write_text('{"schema": 1}\n', encoding="utf-8")
            hw.chmod(0o644)

            check_env_py = (
                "import os, sys; "
                "assert os.environ.get('VEGAJET_HW_PROFILE', '').endswith('hw_profile.json'); "
                "assert os.environ.get('VEGAJET_CARD_MASK') == '0'; "
                "assert os.environ.get('VEGAJET_TP') == '1'"
            )
            proc = run_cli(
                "--cards", "0",
                "--tp", "1",
                "--max-sec", "30",
                "--out-dir", str(out_dir),
                "--hw-profile", str(hw),
                "--drm-root", str(tmp / "no_drm"),
                "--cmd", sys.executable, "-c", check_env_py,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("WARNING: hw_profile is writable", proc.stderr)
            meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["hw_profile_writable_warning"])
            self.assertFalse(meta["hw_profile_mutated"])

    def test_hw_profile_mutation_fails_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "out"
            hw = tmp / "hw_profile.json"
            hw.write_text('{"schema": 1}\n', encoding="utf-8")
            hw.chmod(0o644)

            mutate_py = f"from pathlib import Path; Path({str(hw)!r}).write_text('mutated')"
            proc = run_cli(
                "--max-sec", "30",
                "--out-dir", str(out_dir),
                "--hw-profile", str(hw),
                "--drm-root", str(tmp / "no_drm"),
                "--cmd", sys.executable, "-c", mutate_py,
            )
            self.assertEqual(proc.returncode, 4)
            meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["hw_profile_mutated"])

    def test_hw_profile_refuses_calibrate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hw = tmp / "hw_profile.json"
            hw.write_text('{"schema": 1}\n', encoding="utf-8")
            proc = run_cli(
                "--max-sec", "30",
                "--hw-profile", str(hw),
                "--drm-root", str(tmp / "no_drm"),
                "--cmd", "vegajet", "doctor", "--calibrate",
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("--calibrate", proc.stderr)

    def test_ras_ecc_delta_fails_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "out"
            drm = tmp / "drm"
            ras = drm / "card0" / "device" / "ras"
            ras.mkdir(parents=True)
            umc = ras / "umc_err_count"
            umc.write_text("ue: 0\nde: 0\n", encoding="utf-8")

            bump = f"from pathlib import Path; Path({str(umc)!r}).write_text('ue: 2\\nde: 1\\n')"
            proc = run_cli(
                "--max-sec", "30",
                "--out-dir", str(out_dir),
                "--drm-root", str(drm),
                "--cmd", sys.executable, "-c", bump,
            )
            self.assertEqual(proc.returncode, 3)
            meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["ras_ue_delta"], 2)
            self.assertEqual(meta["ras_de_delta"], 1)
            self.assertTrue(meta["ras_available"])

    def test_validation_tp_vs_cards_and_cli_parsing(self) -> None:
        mod = load_rig_run()
        flags, cmd = mod.split_cli_and_cmd(["--cmd", "echo hello", "--cards", "0"])
        self.assertEqual(flags, ["--cards", "0"])
        self.assertEqual(cmd, ["echo", "hello"])

        flags2, cmd2 = mod.split_cli_and_cmd(["--cards", "0,1", "--", "python3", "-V"])
        self.assertEqual(flags2, ["--cards", "0,1"])
        self.assertEqual(cmd2, ["python3", "-V"])

        proc = run_cli("--cards", "0", "--tp", "2", "--max-sec", "30", "--cmd", "true")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("exceeds", proc.stderr)


if __name__ == "__main__":
    unittest.main()
