# SPDX-License-Identifier: AGPL-3.0-only
"""CPU/offline regressions for the pinned engine download metadata."""
import pathlib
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
                if "sha256" in f:
                    self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")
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


if __name__ == "__main__":
    unittest.main()
