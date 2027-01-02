# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the documented CLI with actual commits and merge bases, without a GPU."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/vj_handoff.py"


class Handoffs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-q")
        self.git("config", "user.name", "Handoff test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("commit", "-qm", "base", "--allow-empty")
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def cli(self, *args, ok=True):
        p = subprocess.run([sys.executable, str(TOOL), *args], cwd=self.root,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode == 0, ok, (p.stdout, p.stderr))
        return p.stdout

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "checkpoint")

    def record(self):
        self.cli("begin", "trial", "Check parsing")
        self.cli("result", "trial", "Malformed input rejected", "--scope", "cpu",
                 "--outcome", "pass", "--evidence", "parser fixture")

    def test_code_needs_finished_log(self):
        (self.root / "tool.py").write_text("pass")
        self.commit()
        self.cli("check", self.base, ok=False)
        self.record()
        self.commit()
        self.cli("check", self.base, ok=False)
        self.cli("result", "trial", "Rig not available", "--scope", "gpu",
                 "--outcome", "blocked", "--evidence", "no device assigned")
        self.cli("handoff", "trial", "Repeat the fixture on the rig")
        self.commit()
        self.cli("check", self.base)
        report = self.cli("report")
        for marker in ("cpu/pass", "gpu/blocked", "Next: Repeat"):
            self.assertIn(marker, report)
        self.cli("handoff", "trial", "overwrite old outcome", ok=False)

    def test_docs_only_and_published_immutability(self):
        (self.root / "guide.md").write_text("example")
        self.commit()
        self.cli("check", self.base)
        self.record()
        self.cli("handoff", "trial", "Review the fixture")
        self.commit()
        published = self.git("rev-parse", "HEAD").strip()
        (self.root / "docs/kb/handoffs/trial.jsonl").unlink()
        self.commit()
        self.cli("check", published, ok=False)

    def test_instruction_markdown_not_exempt(self):
        (self.root / "AGENTS.md").write_text("tooling policy")
        self.commit()
        self.cli("check", self.base, ok=False)

    def test_run_requires_open_id_and_preserves_exit_without_raw_capture(self):
        marker = self.root / "attempted"
        command = [sys.executable, "-c", "open('attempted','w').close();raise SystemExit(7)"]
        args = ["run", "--scope", "cpu", "--evidence", "example test", "trial", "Run fixture", "--"]
        self.cli(*args, *command, ok=False)
        self.assertFalse(marker.exists())
        self.cli("begin", "trial", "Hypothesis")
        result = subprocess.run([sys.executable, str(TOOL), *args, *command], cwd=self.root)
        self.assertEqual(result.returncode, 7)
        self.assertTrue(marker.exists())
        self.cli(*args, sys.executable, "-c", "pass")
        self.cli(*args, "missing-command-vj-fixture", ok=False)
        self.cli("handoff", "trial", "Check anomalous return")
        report = self.cli("report")
        for marker in ("cpu/fail: Exit 7", "cpu/pass: Exit 0", "cpu/blocked: Could not launch"):
            self.assertIn(marker, report)
        self.assertNotIn("SystemExit", report)

    def test_committed_utc_spellings_are_equivalent_but_time_cannot_reverse(self):
        self.record()
        self.cli("handoff", "trial", "Run the next step")
        journal = self.root / "docs/kb/handoffs/trial.jsonl"
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        # Same instant opaquely encoded by three different harness events.
        for row, zone in zip(rows, ("Z", "+00:00", "Z")):
            row["at"] = "2027-01-01T10:00:00" + zone
        def write_rows():
            journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.commit()
        write_rows()
        self.cli("check", self.base)
        rows[1]["at"] = "2027-01-01T09:59:59+00:00"
        write_rows()
        self.cli("check", self.base, ok=False)
        rows[1]["at"] = "2027-01-01T10:00:00+01:00"
        write_rows()
        self.cli("check", self.base, ok=False)

    def test_published_handoffs_use_one_search_without_copying_private_state(self):
        self.record()
        self.cli("result", "trial", "Calibration missing", "--scope", "simulation",
                 "--outcome", "blocked", "--evidence", "fixturetrace")
        self.cli("handoff", "trial", "Collect a paired calibration")
        kb = self.root / "tools/kb"
        kb.mkdir(parents=True)
        shutil.copyfile(TOOL, kb.parent / TOOL.name)
        query = kb / "search.py"
        shutil.copyfile(TOOL.parent / "kb/search.py", query)
        dataset = kb / "kb.jsonl"
        curated = '{"title":"fixturetrace old note", "kind":"win", "engine":"hy41"}\n'
        dataset.write_text(curated)
        (self.root / "state").mkdir()
        (self.root / "state/raw.txt").write_text("dontindexthis")
        def search(*args, ok=True):
            proc = subprocess.run([sys.executable, str(query), *args], cwd=self.root,
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode == 0, ok, (proc.stdout, proc.stderr))
            return proc.stdout
        self.assertNotIn("[handoff]", search("fixturetrace"))
        together = search("fixturetrace", "--include-handoffs")
        for marker in ("[handoff] repo:", "simulation/blocked", "1 pass, 1 blocked", "Next: Collect", "[win] hy41:",
                       "source: docs/kb/handoffs/trial.jsonl"):
            self.assertIn(marker, together)
        self.assertNotIn("[win]", search("fixturetrace", "--kind", "handoff"))
        self.assertNotIn("[handoff]", search("fixturetrace", "--engine", "hy41", "--include-handoffs"))
        self.assertIn("0 result(s)", search("dontindexthis", "--include-handoffs"))
        self.assertEqual(dataset.read_text(), curated)
        (self.root / "docs/kb/handoffs/trial.jsonl").write_text('{"invalid":true}\n')
        search("fixturetrace", "--include-handoffs", ok=False)

    def test_bad_ids_and_records(self):
        self.cli("begin", "../escape", "bad ID", ok=False)
        self.cli("begin", "trial", "First test")
        self.cli("begin", "trial", "overwrite", ok=False)
        self.cli("handoff", "trial", "without evidence", ok=False)
        self.assertIn("OPEN", self.cli("report"))
        (self.root / "docs/kb/handoffs/trial.jsonl").write_text('{"kind":"begin"}\n')
        self.commit()
        self.cli("check", self.base, ok=False)

    def test_symlink_not_accepted(self):
        self.record()
        self.cli("handoff", "trial", "Review")
        folder = self.root / "docs/kb/handoffs"
        (folder / "copy.jsonl").symlink_to("trial.jsonl")
        self.commit()
        self.cli("check", self.base, ok=False)
