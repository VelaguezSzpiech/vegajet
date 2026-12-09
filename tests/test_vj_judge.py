#!/usr/bin/env python3
"""CPU-only tests for the evaluation plane; no GPU or external service."""

import csv
from contextlib import closing
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


class JudgeTest(unittest.TestCase):
    def test_operator_optional_run_is_recorded_and_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state'
            kb = Path(tmp) / 'kb'
            run = subprocess.run([sys.executable, str(ROOT / 'tools/vj_judge.py'),
                                  '--tier', '1', '--state-dir', str(state), '--kb-dir', str(kb),
                                  '--task-id', 'cpu-ledger-test'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            with closing(sqlite3.connect(state / 'vj_opt.db')) as db:
                self.assertEqual(db.execute('SELECT task_id,tier,status,metric_ms FROM runs').fetchall(),
                                 [('cpu-ledger-test', 1, 'PASS', None)])
            with (kb / 'EXPERIMENT_LEDGER.tsv').open() as stream:
                row, = csv.DictReader(stream, delimiter='\t')
            self.assertEqual(row['task_id'], 'cpu-ledger-test')
            self.assertIn('Recent measured dead ends', (kb / 'DEAD_ENDS.md').read_text())

    def test_ctest_exclusion_is_literal_and_anchored(self):
        from vj_judge import ctest_command
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'xfail.txt'
            path.write_text('# snapshot\ntest_cli_reference\ntest\\.other\n')
            command = ctest_command(Path('build-cpu'), path, 12)
            self.assertEqual(command[command.index('-j') + 1], '12')
            self.assertEqual(command[command.index('--exclude-regex') + 1],
                             r'^(test_cli_reference|test\.other)$')
            path.write_text('.*\n')
            with self.assertRaises(ValueError):
                ctest_command(Path('build-cpu'), path, 12)

    def test_ctest_fails_on_unlisted_similarly_named_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / 'fixture'
            repo.mkdir()
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            (repo / 'tools').mkdir()
            (repo / 'tools/vj_baseline_xfail.txt').write_text('test_cli_reference\n')
            cmake = repo / 'CMakeLists.txt'
            cmake.write_text('cmake_minimum_required(VERSION 3.16)\nproject(Fixture NONE)\nenable_testing()\n'
                             'add_test(NAME good COMMAND "${CMAKE_COMMAND}" -E true)\n'
                             'add_test(NAME test_cli_reference COMMAND "${CMAKE_COMMAND}" -E false)\n')
            subprocess.run(['git', '-c', 'user.name=CPU Fixture', '-c', 'user.email=fixture@example.invalid',
                            'commit', '-qm', 'Fixture', '--allow-empty'], cwd=repo, check=True)
            cmd = [sys.executable, str(ROOT / 'tools/vj_judge.py'), '--repo', str(repo), '--tier', '2',
                   '--configure', '--jobs', '2']
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with cmake.open('a') as stream:
                stream.write('add_test(NAME test_cli_reference_new COMMAND "${CMAKE_COMMAND}" -E false)\n')
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn('test_cli_reference_new', result.stdout)

    def test_candidate_must_beat_both_flanks_strictly(self):
        from vj_judge import compare_arms
        self.assertEqual(compare_arms(10.0, 9.9, 10.1), False)
        self.assertEqual(compare_arms(10.0, 9.89, 10.1), True)
        self.assertEqual(compare_arms(11.0, 9.95, 10.0), False)

    def test_timed_token_ids_must_be_present_and_repeatable(self):
        from vj_judge import PARITY_FAIL, Reject
        from vj_judge_rig import parity_tokens
        text = '[vegajet] sweep token IDs 0: 12 34\n[vegajet] sweep token IDs 1: 12 34\n'
        self.assertEqual(parity_tokens(text, 2, 2, PARITY_FAIL), [12, 34])
        for bad in (text.replace('IDs 1: 12', 'IDs 1: 13'), text.splitlines()[0]):
            with self.assertRaises(Reject):
                parity_tokens(bad, 2, 2, PARITY_FAIL)

    def test_kernel_dependency_closure_follows_transitive_includes(self):
        from vj_judge import include_closure
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'nested').mkdir()
            (root / 'one.hip').write_text('#include "middle.hiph"\n')
            (root / 'middle.hiph').write_text('#include "nested/two.hpp"\n')
            (root / 'nested/two.hpp').write_text('#include "middle.hiph"\n')
            self.assertEqual(include_closure(root, {'one.hip'}, {}), {'one.hip', 'middle.hiph', 'nested/two.hpp'})

    def test_sweep_uses_emitted_tokens_and_drops_warmup(self):
        from vj_judge import parse_sweep
        rows = [f'[vegajet] sweep run {i}: 10 prompt + 5 generated, wall 100.0 ms '
                f'(prefill 1.0, decode {ms:.1f}, 0.00 ms/token, 0.0 tok/s, spec=0/0 '
                'mean_accept=0.00), tokens == run 0' for i, ms in enumerate((99, 20, 15, 25))]
        self.assertEqual(parse_sweep('\n'.join(rows), 3), (4.0, 5))
        with self.assertRaises(ValueError):
            parse_sweep('\n'.join(rows).replace('spec=0/0', 'spec=0/1'), 3)


if __name__ == '__main__':
    unittest.main()
