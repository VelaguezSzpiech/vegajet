#!/usr/bin/env python3
"""Exercise the local save command with two disposable repositories and no real Git."""
import contextlib
import io
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'save.py'


class SaveTests(unittest.TestCase):
    def setUp(self):
        # Even if the import guard regresses, prohibit subprocess calls and real scans.
        with patch('subprocess.run', side_effect=AssertionError), patch('os.walk', side_effect=AssertionError):
            self.main = runpy.run_path(str(SOURCE))['main']
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        base = Path(workspace.name).resolve()
        self.roots = [base / 'tools', base / 'notes']
        for d in self.roots:
            (d / '.git').mkdir(parents=True)
        self.scans = []
        self.calls = []

        def files(root, kind):
            self.scans.append((root, kind))
            return []

        def git(root, *args, **kw):
            self.calls.append((root, *args))
            return 'modified' if args[0] == 'status' else 'test'

        self.main.__globals__.update(WHOLE=self.roots[:1], NOTES=self.roots[1:], files=files, git=git)
        ctx = contextlib.ExitStack()
        self.addCleanup(ctx.close)
        ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
        ctx.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def test_usage_does_not_scan_or_commit(self):
        for argv in (['--help'], ['-h'], ['--hel'], ['--lst'], ['--unknown'], ['bad'],
                     ['--project'], ['--project', 'foreign'], ['--list', 'bad']):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as exc:
                self.main(argv)
            self.assertEqual(exc.exception.code, 0 if argv[0] in ('--help', '-h') else 2)
        self.assertEqual(self.scans, [])
        self.assertEqual(self.calls, [])

    def test_project_list(self):
        self.main(['--list', '--project', 'notes'])
        self.assertEqual(self.scans, [(self.roots[1], 'notes')])
        self.assertEqual(self.calls, [])

    def test_project_commit(self):
        self.main(['--project', 'tools'])
        self.assertEqual(self.scans, [(self.roots[0], 'whole')])
        self.assertEqual({row[0] for row in self.calls}, {self.roots[0]})
        self.assertEqual(sum(row[1] == 'commit' for row in self.calls), 1)
        self.assertNotIn('Co-Authored-By', next(row[-1] for row in self.calls if row[1] == 'commit'))

    def test_default_save_still_visits_registered_repositories(self):
        self.main([])
        self.assertEqual([row[0] for row in self.calls if row[1] == 'commit'], self.roots)


if __name__ == '__main__':
    unittest.main()
