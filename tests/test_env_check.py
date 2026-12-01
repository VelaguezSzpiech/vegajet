# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/env_check.py (CPU-only, never touches GPUs or /dev/kfd)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "env_check.py"


def load_env_check():
    spec = importlib.util.spec_from_file_location("env_check", TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy()
    run_env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True,
        text=True,
        env=run_env,
        timeout=10,
    )


class TestEnvCheck(unittest.TestCase):
    def test_self_test_cli(self) -> None:
        proc = run_cli("--self-test")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["tool"], "env_check")
        self.assertEqual(payload["status"], "SELF_TEST_PASS")

    def test_json_output_fast_and_complete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t0 = time.monotonic()
            proc = run_cli("--json", "--root", str(ROOT), "--drm-root", str(Path(td) / "no_drm"))
            elapsed = time.monotonic() - t0
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertLess(elapsed, 5.0)

            data = json.loads(proc.stdout)
            for key in ("git", "oracle_freeze", "compilers", "build_dirs", "drm", "gpuq", "elapsed_sec"):
                self.assertIn(key, data)

            self.assertIn("branch", data["git"])
            self.assertIn("head", data["git"])
            self.assertIsInstance(data["git"]["dirty"], bool)

            self.assertTrue(data["oracle_freeze"]["ok"])
            self.assertEqual(data["oracle_freeze"]["status"], "PASS")

            for comp in ("clang++", "g++", "ninja", "ccache", "lld"):
                self.assertIn(comp, data["compilers"])
                self.assertIsInstance(data["compilers"][comp]["available"], bool)

            for bdir in ("build-cpu", "build-gpu", "build"):
                self.assertIn(bdir, data["build_dirs"])
                self.assertIsInstance(data["build_dirs"][bdir]["present"], bool)

            self.assertTrue(data["drm"]["skipped"])
            self.assertEqual(data["drm"]["card_count"], 0)
            self.assertIsInstance(data["gpuq"]["available"], bool)

    def test_human_output_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc = run_cli("--human", "--root", str(ROOT), "--drm-root", str(Path(td) / "no_drm"))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            for label in ("VegaJet Environment Check", "Git Branch", "Oracle Freeze", "Compilers", "Build Dirs", "DRM / RAS ECC", "gpuq"):
                self.assertIn(label, proc.stdout)

    def test_probe_drm_healthy_and_unhealthy(self) -> None:
        mod = load_env_check()
        with tempfile.TemporaryDirectory() as td:
            drm = Path(td) / "drm"
            ras0 = drm / "card0" / "device" / "ras"
            ras1 = drm / "card1" / "device" / "ras"
            ras0.mkdir(parents=True)
            ras1.mkdir(parents=True)
            (ras0 / "umc_err_count").write_text("ue: 0\nde: 0\n", encoding="utf-8")
            (ras1 / "gfx_err_count").write_text("ue: 0\nde: 0\n", encoding="utf-8")

            ok = mod.probe_drm(drm)
            self.assertFalse(ok["skipped"])
            self.assertEqual(ok["card_count"], 2)
            self.assertTrue(ok["healthy"])
            self.assertEqual(ok["ras_ue"], 0)
            self.assertEqual(ok["ras_de"], 0)

            (ras1 / "gfx_err_count").write_text("ue: 3\nde: 1\n", encoding="utf-8")
            bad = mod.probe_drm(drm)
            self.assertFalse(bad["healthy"])
            self.assertEqual(bad["ras_ue"], 3)
            self.assertEqual(bad["ras_de"], 1)

    def test_probe_build_dirs_and_missing_oracle(self) -> None:
        mod = load_env_check()
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td)
            (fake_root / "build-cpu").mkdir()
            (fake_root / "build-cpu" / "build.ninja").write_text("", encoding="utf-8")
            (fake_root / "build").mkdir()
            (fake_root / "build" / "Makefile").write_text("", encoding="utf-8")

            bdirs = mod.probe_build_dirs(fake_root)
            self.assertTrue(bdirs["build-cpu"]["present"])
            self.assertEqual(bdirs["build-cpu"]["generator"], "ninja")
            self.assertFalse(bdirs["build-gpu"]["present"])
            self.assertTrue(bdirs["build"]["present"])
            self.assertEqual(bdirs["build"]["generator"], "make")

            oracle = mod.probe_oracle_freeze(fake_root)
            self.assertFalse(oracle["ok"])
            self.assertEqual(oracle["status"], "MISSING")


if __name__ == "__main__":
    unittest.main()
