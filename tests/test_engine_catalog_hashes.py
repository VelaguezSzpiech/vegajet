# SPDX-License-Identifier: AGPL-3.0-only
"""CPU/offline regressions for the pinned engine download metadata."""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import runpy
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class EngineCatalogHashes(unittest.TestCase):
    def test_pins_are_valid(self):
        runner = runpy.run_path(str(ROOT / "vegajet-run"))
        for engine in runner["ENGINES"].values():
            for f in engine["files"]:
                self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")
        license_file = next(f for f in runner["ENGINES"]["mistral-nano"]["files"] if f["path"] == "LICENSE.md")
        self.assertEqual(license_file["sha256"], "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b")
        first = runner["ENGINES"]["deepseek-iq1m"]["files"][0]
        # LFS object ID from the pinned HF revision's tree, not a truncated bad digest.
        self.assertEqual(first["sha256"], "d382675d3c36746e39bc332d8917df124b4f27c8383c4ae3700cf436d4dcbf60")
        self.assertTrue(first["path"].endswith("." + "gguf"))

    def test_reject_bad_pin_before_creating_directory(self):
        runner = runpy.run_path(str(ROOT / "vegajet-run"))
        runner["ENGINES"]["deepseek-iq1m"]["files"][0]["sha256"] = "0" * 65
        with tempfile.TemporaryDirectory() as d:
            dest = pathlib.Path(d) / "weights"
            with self.assertRaises(SystemExit) as exc:
                runner["download"](types.SimpleNamespace(name="deepseek-iq1m", model=str(dest)))
            self.assertEqual(exc.exception.code, 1)
            self.assertFalse(dest.exists())


    def test_exact_cli_verifies_and_refuses_unpinned_sidecars(self):
        # Run the actual launcher with only its catalog replaced. No curl executable or GPU
        # is present in this process; valid local files and equal-length corrupt files differ.
        data = b"fixture-license"
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            script, cat, dest = root / "vegajet-run", root / "engines/engines.json", root / "weights"
            shutil.copyfile(ROOT / "vegajet-run", script)
            cat.parent.mkdir()
            dest.mkdir()
            sidecar = dest / "LICENSE.md"
            item = {"path": sidecar.name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                    "repo": "fixture/fixture", "rev": "0" * 40}

            def invoke(folder):
                cat.write_text(json.dumps({"mistral-nano": {"files": [item]}}))
                return subprocess.run([sys.executable, str(script), "download", "mistral-nano", "--verify",
                                       "--model", str(folder)], env={**os.environ, "PATH": ""},
                                      text=True, capture_output=True, timeout=10)

            sidecar.write_bytes(data)
            self.assertEqual(invoke(dest).returncode, 0)
            sidecar.write_bytes(bytes(len(data)))
            bad = invoke(dest)
            self.assertEqual(bad.returncode, 1)
            self.assertIn("checksum differs: LICENSE.md", bad.stderr)
            del item["sha256"]
            fresh = root / "not-created"
            bad = invoke(fresh)
            self.assertEqual(bad.returncode, 1)
            self.assertIn("invalid pinned SHA-256", bad.stderr)
            self.assertFalse(fresh.exists())


if __name__ == "__main__":
    unittest.main()
