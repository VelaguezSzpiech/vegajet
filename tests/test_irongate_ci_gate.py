# SPDX-License-Identifier: AGPL-3.0-only
"""Regression tests for the CI gate, independent of GPU, LLVM and model assets."""
import importlib.util
import pathlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1] / 'tools' / 'irongate'

def module(name):
    spec = importlib.util.spec_from_file_location('irongate_gate_' + name, ROOT / (name + '.py'))
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


class IronGateGates(unittest.TestCase):
    def test_partial_or_empty_oracles_fail_closed(self):
        check = module('selftest').oracle_checks
        for rc, text, want in ((0, '', False), (0, 'ALL PASS', False), (0, 'PASS a\nALL PASS', False),
                               (1, 'PASS a\nPASS b\nALL PASS', False),
                               (0, 'PASS a\nPASS b\nFAIL c\nALL PASS', False),
                               (0, 'PASS a\nPASS b', False), (0, 'PASS a\nPASS b\nALL PASS', True)):
            with self.subTest(rc=rc, text=text):
                self.assertEqual(check(subprocess.CompletedProcess([], rc, text), 2)[1], want)

    def test_missing_manifest_or_trace_cannot_certify_partial_corpus(self):
        c = module('cases')
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            with patch.object(c, 'TABLE', str(d/'cases.tsv')), patch.object(c, 'T', tmp + '/'):
                with self.assertRaises(FileNotFoundError):
                    c.load(strict=True)
                (d/'cases.tsv').write_text('known\tkernel\t1\t0\tone\nlost\tkernel\t1\t0\ttwo\n')
                (d/'one').touch()
                self.assertEqual(len(c.load()), 1)
                with self.assertRaisesRegex(ValueError, 'lost'):
                    c.load(strict=True)
                (d/'two').touch()
                self.assertEqual(len(c.load(strict=True)), 2)

    def test_partial_or_mislabeled_release_corpus(self):
        check = module('selftest').corpus_ok
        rows = [(str(i), 'op' if i < 5 else 'kernel', 2.) for i in range(64)]
        self.assertTrue(check(rows, False))
        self.assertFalse(check(rows, True))
        self.assertFalse(check(rows[:-1], False))
        self.assertFalse(check(rows[:-1]+[rows[-2]], False))
        self.assertFalse(check(rows[:-1]+[('k', 'kernel', float('nan'))], False))
