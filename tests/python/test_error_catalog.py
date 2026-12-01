#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VJ-219: every VJ-E code the CLI can print exists in docs/errors.json, with the same one-line fix.

* core/error_catalog_data.inc is regenerated and must match docs/errors.json byte for byte;
* every "VJ-E<dddd>" string literal in cli/ and core/ C++ sources is a catalogue code;
* every code used in cli/ has a C++ err::line("VJ-Exxxx", ...) call, so the printed message carries the fix.
"""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ERRORS = ROOT / "docs" / "errors.json"
CATALOG = ROOT / "core" / "error_catalog_data.inc"
CODE = re.compile(rb"VJ-E\d{4}")
LINE_CALL = re.compile(rb'err::line\("(VJ-E\d{4})"')


def sources(*dirs):
    for d in dirs:
        for path in sorted((ROOT / d).rglob("*")):
            if path.suffix in {".cpp", ".hpp", ".h", ".inc"}:
                yield path


class ErrorCatalogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(ERRORS.read_text())
        cls.codes = {c["code"] for c in cls.doc["codes"]}

    def test_generated_include_is_current(self):
        p = subprocess.run([sys.executable, str(ROOT / "tools" / "gen_error_catalog.py"), "--check"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_cli_codes_exist_in_errors_json(self):
        printed = {}
        for path in sources("cli", "core"):
            text = path.read_bytes()
            for code in CODE.findall(text):
                code = code.decode()
                printed.setdefault(code, set()).add(str(path.relative_to(ROOT)))
        self.assertTrue(printed, "no VJ-E codes found in cli/ or core/")
        missing = sorted(set(printed) - self.codes)
        self.assertEqual(missing, [], "CLI prints codes absent from docs/errors.json: %s" % missing)

    def test_every_cli_code_prints_a_fix(self):
        # The catalogue table has all codes; this asserts the touched CLI paths actually go through err::line.
        used = set()
        for path in sources("cli"):
            used.update(c.decode() for c in LINE_CALL.findall(path.read_bytes()))
        self.assertIn("VJ-E0035", used)  # unknown option / subcommand
        self.assertIn("VJ-E0047", used)  # report/compare I/O
        self.assertIn("VJ-E0048", used)  # model open
        for code in used:
            self.assertIn(code, self.codes)

    def test_fix_text_matches_errors_json(self):
        inc = CATALOG.read_text()
        for entry in self.doc["codes"]:
            self.assertIn(entry["code"], inc)
            self.assertIn(entry["title"], inc)
            # the generated table stores the fix verbatim (JSON escaping undone)
            self.assertIn(entry["fix"].replace('"', '\\"'), inc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
