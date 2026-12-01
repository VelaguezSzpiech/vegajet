# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/metrics_manifest.py (VJ-102)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "metrics_manifest.py"
MANIFEST_PATH = REPO_ROOT / "METRICS_MANIFEST.json"


def run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


class TestMetricsManifest(unittest.TestCase):
    def test_determinism_and_formatting(self) -> None:
        r1 = run_cli("--json")
        r2 = run_cli("--json")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertEqual(r1.stdout, r2.stdout)
        self.assertTrue(r1.stdout.endswith("\n"))
        self.assertNotIn(str(REPO_ROOT), r1.stdout)

        data = json.loads(r1.stdout)
        re_encoded = json.dumps(data, sort_keys=True, indent=2) + "\n"
        self.assertEqual(r1.stdout, re_encoded)
        for forbidden_key in ("timestamp", "generated_at", "commit", "host", "cwd"):
            self.assertNotIn(forbidden_key, data)

    def test_schema_keys_and_consistency(self) -> None:
        r = run_cli("--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)

        self.assertEqual(data["schema"], "vegajet.metrics_manifest.v1")
        self.assertIn("categories", data)
        self.assertIn("tests", data)
        self.assertIn("kernels", data)
        self.assertIn("totals", data)

        expected_cats = {"cpp_headers", "hip_kernels", "python", "cmake_docs", "other"}
        self.assertEqual(set(data["categories"].keys()), expected_cats)

        cat_files = 0
        cat_lines = 0
        for cat in expected_cats:
            entry = data["categories"][cat]
            self.assertIsInstance(entry["files"], int)
            self.assertIsInstance(entry["lines"], int)
            self.assertGreaterEqual(entry["files"], 0)
            self.assertGreaterEqual(entry["lines"], 0)
            cat_files += entry["files"]
            cat_lines += entry["lines"]

        totals = data["totals"]
        self.assertEqual(totals["tracked_files"], totals["text_files"] + totals["binary_files"])
        self.assertEqual(totals["tracked_files"], cat_files)
        self.assertEqual(totals["tracked_lines"], cat_lines)
        self.assertGreater(totals["tracked_files"], 0)
        self.assertGreater(totals["tracked_lines"], 0)

        self.assertEqual(data["tests"]["path"], "tests")
        self.assertGreater(data["tests"]["files"], 0)
        self.assertGreater(data["tests"]["lines"], 0)

        self.assertEqual(data["kernels"]["path"], "ops/kernels")
        self.assertGreater(data["kernels"]["files"], 0)
        self.assertGreater(data["kernels"]["hip_sources"], 0)
        self.assertGreater(data["kernels"]["lines"], 0)

    def test_repo_manifest_check_passes(self) -> None:
        self.assertTrue(MANIFEST_PATH.is_file(), "METRICS_MANIFEST.json must exist")
        r = run_cli("--check")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_synthetic_repo_write_check_and_stale_detection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vj-manifest-test-") as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

            (repo / "src").mkdir()
            (repo / "src" / "a.cpp").write_text("int main() {\n  return 0;\n}\n", encoding="utf-8")
            (repo / "ops" / "kernels").mkdir(parents=True)
            (repo / "ops" / "kernels" / "k.hip").write_text("// kernel\n__global__ void k() {}\n", encoding="utf-8")
            (repo / "tests").mkdir()
            (repo / "tests" / "test_a.py").write_text("assert True\n", encoding="utf-8")
            (repo / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n", encoding="utf-8")
            (repo / "blob.bin").write_bytes(b"\x00\x01\x02\x03")

            subprocess.run(["git", "add", "."], cwd=repo, check=True)

            # Missing manifest -> --check fails with rc=1
            r_missing = run_cli("--repo", str(repo), "--check")
            self.assertEqual(r_missing.returncode, 1)
            self.assertIn("missing", r_missing.stderr.lower())

            # --write creates manifest -> --check passes
            r_write = run_cli("--repo", str(repo), "--write")
            self.assertEqual(r_write.returncode, 0, r_write.stderr)
            manifest_file = repo / "METRICS_MANIFEST.json"
            self.assertTrue(manifest_file.is_file())

            r_ok = run_cli("--repo", str(repo), "--check")
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)

            # Verify exact counts
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertEqual(data["categories"]["cpp_headers"], {"files": 1, "lines": 3})
            self.assertEqual(data["categories"]["hip_kernels"], {"files": 1, "lines": 2})
            self.assertEqual(data["categories"]["python"], {"files": 1, "lines": 1})
            self.assertEqual(data["categories"]["cmake_docs"], {"files": 1, "lines": 1})
            self.assertEqual(data["categories"]["other"], {"files": 1, "lines": 0})
            self.assertEqual(data["tests"], {"files": 1, "lines": 1, "path": "tests"})
            self.assertEqual(data["kernels"], {"files": 1, "hip_sources": 1, "lines": 2, "path": "ops/kernels"})
            self.assertEqual(
                data["totals"],
                {"binary_files": 1, "text_files": 4, "tracked_files": 5, "tracked_lines": 7},
            )

            # Adding METRICS_MANIFEST.json to git must NOT make it stale
            subprocess.run(["git", "add", "METRICS_MANIFEST.json"], cwd=repo, check=True)
            r_tracked = run_cli("--repo", str(repo), "--check")
            self.assertEqual(r_tracked.returncode, 0, r_tracked.stderr)

            # Modifying a tracked file makes --check fail with diff summary
            (repo / "tests" / "test_a.py").write_text("assert True\nassert 1 == 1\n", encoding="utf-8")
            r_stale = run_cli("--repo", str(repo), "--check")
            self.assertEqual(r_stale.returncode, 1)
            self.assertIn("stale", r_stale.stderr.lower())
            self.assertIn("--- a/METRICS_MANIFEST.json", r_stale.stderr)


if __name__ == "__main__":
    unittest.main()
