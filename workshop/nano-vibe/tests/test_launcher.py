"""Launcher regressions that do not request GPU access."""
from __future__ import annotations

from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "nano-vibe-launcher"


class LauncherTest(unittest.TestCase):
    def test_direct_execution_uses_bash_and_rejects_unknown_launcher_name(self):
        # Executing the file directly exercises its shebang, unlike `bash -n`.
        # Name validation happens before port, model, or GPUQ operations.
        result = subprocess.run(
            [str(LAUNCHER), "--invalid"],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, 2, result)
        self.assertIn("Unknown Nano-Vibe launcher", result.stderr)
        self.assertNotIn("Illegal option", result.stderr)
        self.assertNotIn("pipefail", result.stderr)

    def test_unverified_preload_fixture_is_not_present(self):
        text = LAUNCHER.read_text()
        self.assertTrue(text.startswith("#!/bin/bash\n"))
        self.assertNotIn("--preload", text)
        self.assertNotIn("M5N_FAST_FIXTURE", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
