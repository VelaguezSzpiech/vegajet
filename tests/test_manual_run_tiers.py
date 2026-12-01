#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tiered execution and preflight flags in ops/rig_jobs/MANUAL_RUN.sh."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANUAL_RUN = REPO_ROOT / "ops" / "rig_jobs" / "MANUAL_RUN.sh"
PRIVACY_AUDIT = REPO_ROOT / "tools" / "privacy_audit.sh"


def _parse_tiers_output(stdout: str) -> dict[str, list[str]]:
    tiers: dict[str, list[str]] = {}
    current: str | None = None
    for raw in stdout.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if line.endswith(":") and not line.startswith(" "):
            current = line[:-1].strip()
            tiers[current] = []
        elif current is not None and line.startswith(" "):
            tiers[current].append(line.strip())
    return tiers


class ManualRunTiersTest(unittest.TestCase):
    def test_bash_syntax(self) -> None:
        res = subprocess.run(
            ["bash", "-n", str(MANUAL_RUN)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_help_flag(self) -> None:
        for flag in ("--help", "-h"):
            res = subprocess.run(
                ["bash", str(MANUAL_RUN), flag],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"{flag} failed: {res.stderr}")
            self.assertIn("--tier", res.stdout)
            self.assertIn("--list-tiers", res.stdout)
            self.assertIn("--preflight", res.stdout)
            self.assertIn("--preflight-only", res.stdout)
            self.assertIn("VEGAJET_MICRO_MODEL_PATH", res.stdout)
            self.assertIn("VEGAJET_SKIP_PREFLIGHT", res.stdout)

    def test_list_tiers_non_empty_and_disjoint(self) -> None:
        res = subprocess.run(
            ["bash", str(MANUAL_RUN), "--list-tiers"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        tiers = _parse_tiers_output(res.stdout)
        self.assertIn("fast", tiers)
        self.assertIn("heavy", tiers)

        fast_steps = tiers["fast"]
        heavy_steps = tiers["heavy"]
        self.assertGreater(len(fast_steps), 0, "fast tier must be non-empty")
        self.assertGreater(len(heavy_steps), 0, "heavy tier must be non-empty")

        # No duplicates within a tier and completely disjoint across tiers
        self.assertEqual(len(fast_steps), len(set(fast_steps)), "duplicate step in fast tier")
        self.assertEqual(len(heavy_steps), len(set(heavy_steps)), "duplicate step in heavy tier")
        overlap = set(fast_steps) & set(heavy_steps)
        self.assertEqual(overlap, set(), f"fast and heavy tiers overlap: {sorted(overlap)}")

        # Spot-check expected classification
        for expected_fast in ("J0", "VJ-403-abi", "VJ-217", "VJ-107-aql", "J5a", "VJ-220", "VJ-221", "VJ-213", "VJ-212"):
            self.assertIn(expected_fast, fast_steps)
        for expected_heavy in ("J1", "J2", "J3", "J4", "VJ-201", "VJ-400", "VJ-208", "J6"):
            self.assertIn(expected_heavy, heavy_steps)

    def test_invalid_tier_rejected(self) -> None:
        res = subprocess.run(
            ["bash", str(MANUAL_RUN), "--tier", "invalid_tier"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("invalid tier", res.stderr)

        env = dict(os.environ)
        env["VEGAJET_MANUAL_TIER"] = "bogus"
        res_env = subprocess.run(
            ["bash", str(MANUAL_RUN), "--list-tiers"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_env.returncode, 2)
        self.assertIn("invalid tier", res_env.stderr)

    def test_preflight_only_heavy_and_fast(self) -> None:
        env_heavy = dict(os.environ)
        env_heavy.pop("VEGAJET_SKIP_PREFLIGHT", None)
        res_heavy = subprocess.run(
            ["bash", str(MANUAL_RUN), "--tier", "heavy", "--preflight-only"],
            cwd=str(REPO_ROOT),
            env=env_heavy,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_heavy.returncode, 0, msg=res_heavy.stdout + "\n" + res_heavy.stderr)
        self.assertIn("campaign_preflight: PASS", res_heavy.stdout)

        # Fast tier preflight with a synthetic ROCm LLVM bin dir and micro-model path
        with tempfile.TemporaryDirectory(prefix="vj_manual_tier_test_") as td:
            rocm_prefix = Path(td) / "rocm"
            llvm_bin = rocm_prefix / "lib" / "llvm" / "bin"
            llvm_bin.mkdir(parents=True, exist_ok=True)
            for tool in ("clang", "lld", "llvm-objdump"):
                p = llvm_bin / tool
                p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                p.chmod(p.stat().st_mode | stat.S_IXUSR)

            env_fast = dict(os.environ)
            env_fast.pop("VEGAJET_SKIP_PREFLIGHT", None)
            env_fast["VEGAJET_ROCM_PATH"] = str(rocm_prefix)
            env_fast["VEGAJET_MICRO_MODEL_PATH"] = str(Path(td) / "micro_model.bin")
            res_fast = subprocess.run(
                ["bash", str(MANUAL_RUN), "--tier=fast", "--preflight-only"],
                cwd=str(REPO_ROOT),
                env=env_fast,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_fast.returncode, 0, msg=res_fast.stdout + "\n" + res_fast.stderr)
            self.assertIn("campaign_preflight: PASS", res_fast.stdout)

    def test_skip_preflight_opt_out(self) -> None:
        env = dict(os.environ)
        env["VEGAJET_SKIP_PREFLIGHT"] = "1"
        res = subprocess.run(
            ["bash", str(MANUAL_RUN), "--tier", "all", "--preflight-only"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("VEGAJET_SKIP_PREFLIGHT=1", res.stdout)

    def test_privacy_audit_clean(self) -> None:
        res = subprocess.run(
            ["bash", str(PRIVACY_AUDIT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
        self.assertIn("PRIVACY AUDIT: PASS", res.stdout)


if __name__ == "__main__":
    unittest.main()
