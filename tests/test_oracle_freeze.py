#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the real guard CLI using disposable fixtures, never the tracked oracle."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

GUARD = Path(__file__).resolve().parents[1] / "tools/check_oracle_freeze.py"
ORACLE = "models/ornith/ornith_gpu.cpp"
RECORD = "tools/oracle_freeze.sha256"


class FreezeGuardTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="vj110-freeze-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / ORACLE
        self.record = self.root / RECORD
        self.source.parent.mkdir(parents=True)
        self.record.parent.mkdir(parents=True)
        self.source.write_bytes(b"reviewed oracle fixture\n")
        self.digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.entry = f"{self.digest}  {ORACLE}\n"
        self.record.write_text(self.entry, encoding="ascii")

    def run_guard(self, ok, message):
        result = subprocess.run([sys.executable, "-B", str(GUARD), "--root", str(self.root)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0 if ok else 1, result.stdout + result.stderr)
        self.assertIn(message, result.stdout + result.stderr)

    def test_exact_bytes(self):
        self.run_guard(True, "ORACLE FREEZE: PASS")

    def test_byte_change(self):
        self.source.write_bytes(self.source.read_bytes() + b" ")
        self.run_guard(False, "changed: expected")

    def test_missing_source(self):
        self.source.unlink()
        self.run_guard(False, "ORACLE FREEZE: FAIL")

    def test_missing_record(self):
        self.record.unlink()
        self.run_guard(False, "ORACLE FREEZE: FAIL")

    def test_wrong_digest(self):
        self.record.write_text("0" * 64 + f"  {ORACLE}\n", encoding="ascii")
        self.run_guard(False, "changed: expected")

    def test_malformed_records(self):
        for record in ["", "not a checksum\n", self.entry * 2,
                       self.entry.replace(ORACLE, "../other.cpp"),
                       self.entry.replace("  ", " "), self.entry.rstrip("\n"),
                       self.entry.replace(self.digest, self.digest.upper()),
                       self.entry.replace("\n", "\r\n")]:
            with self.subTest(record=record):
                self.record.write_bytes(record.encode("ascii"))
                self.run_guard(False, "exactly one canonical SHA-256 entry")

    def test_intentional_update_fixture_only(self):
        self.source.write_bytes(b"intentionally reviewed next fixture\n")
        self.run_guard(False, "changed: expected")
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.record.write_text(f"{digest}  {ORACLE}\n", encoding="ascii")
        self.run_guard(True, "ORACLE FREEZE: PASS")


if __name__ == "__main__":
    unittest.main()
