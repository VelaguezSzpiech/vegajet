#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/state_ledger.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPT_PATH = TOOLS_DIR / "state_ledger.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import state_ledger  # noqa: E402


class TestStateLedger(unittest.TestCase):
    def test_default_capability_exclusions(self) -> None:
        ledger = state_ledger.default_ledger()
        grouped = state_ledger.tickets_by_tag(ledger)

        self.assertEqual(
            set(grouped["blocked:hw"]),
            {"VJ-301", "VJ-307", "VJ-312", "VJ-310", "VJ-401", "VJ-402", "VJ-311"},
        )
        self.assertEqual(set(grouped["blocked:win"]), {"VJ-216"})
        self.assertEqual(
            set(grouped["unwired"]),
            {"VJ-201", "VJ-304", "VJ-306", "VJ-400", "VJ-402", "VJ-309"},
        )

    def test_filter_runnable_excludes_hw_and_win(self) -> None:
        ledger = state_ledger.default_ledger()
        tickets = [
            "VJ-105",
            "VJ-107",
            "VJ-203",
            "VJ-216",
            "VJ-301",
            "VJ-307",
            "VJ-310",
            "VJ-311",
            "VJ-312",
            "VJ-401",
            "VJ-402",
            "VJ-201",
        ]
        runnable, excluded = state_ledger.filter_runnable(tickets, ledger)
        self.assertEqual(runnable, ["VJ-105", "VJ-107", "VJ-203", "VJ-201"])
        self.assertEqual(
            set(excluded.keys()),
            {"VJ-216", "VJ-301", "VJ-307", "VJ-310", "VJ-311", "VJ-312", "VJ-401", "VJ-402"},
        )
        self.assertEqual(excluded["VJ-216"], ["blocked:win"])
        self.assertEqual(excluded["VJ-301"], ["blocked:hw"])
        self.assertEqual(excluded["VJ-402"], ["blocked:hw"])

    def test_filter_runnable_exclude_unwired(self) -> None:
        ledger = state_ledger.default_ledger()
        tickets = ["VJ-105", "VJ-201", "VJ-304", "VJ-306", "VJ-309", "VJ-400", "VJ-402"]
        runnable, excluded = state_ledger.filter_runnable(
            tickets, ledger, exclude_unwired=True
        )
        self.assertEqual(runnable, ["VJ-105"])
        self.assertEqual(
            set(excluded.keys()),
            {"VJ-201", "VJ-304", "VJ-306", "VJ-309", "VJ-400", "VJ-402"},
        )
        self.assertEqual(excluded["VJ-402"], ["blocked:hw", "unwired"])

    def test_summary_generation(self) -> None:
        ledger = state_ledger.default_ledger()
        summary = state_ledger.render_summary(ledger)
        self.assertIn("VegaJet State Ledger Summary", summary)
        self.assertIn("blocked:hw=7", summary)
        self.assertIn("blocked:win=1", summary)
        self.assertIn("unwired=6", summary)
        self.assertIn("64-multiple theory", summary)

    def test_ledger_save_load_and_set_ticket(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "state_ledger.json"
            ledger = state_ledger.default_ledger()
            state_ledger.set_ticket(ledger, "VJ-999", ["blocked:hw"], "Test custom hw")
            state_ledger.save_ledger(ledger, ledger_path)

            reloaded = state_ledger.load_ledger(ledger_path)
            runnable, excluded = state_ledger.filter_runnable(
                ["VJ-105", "VJ-999"], reloaded
            )
            self.assertEqual(runnable, ["VJ-105"])
            self.assertEqual(excluded, {"VJ-999": ["blocked:hw"]})

    def test_cli_self_test(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("PASS", proc.stdout)

    def test_cli_filter_runnable_json_and_summary(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--filter-runnable",
                "VJ-105,VJ-216,VJ-301,VJ-402,VJ-213",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["runnable"], ["VJ-105", "VJ-213"])
        self.assertEqual(set(data["excluded"].keys()), {"VJ-216", "VJ-301", "VJ-402"})

        proc_sum = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--summary", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_sum.returncode, 0, msg=proc_sum.stderr)
        summary_data = json.loads(proc_sum.stdout)
        self.assertEqual(summary_data["counts"]["blocked:hw"], 7)
        self.assertEqual(summary_data["counts"]["blocked:win"], 1)
        self.assertEqual(summary_data["counts"]["unwired"], 6)


if __name__ == "__main__":
    unittest.main()
