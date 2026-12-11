#!/usr/bin/env python3
"""End-to-end CPU tests for the standalone optimization loop."""

import csv
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))


class Harness(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.local = Path(temp.name)
        self.repo = self.local / 'repo'
        self.repo.mkdir()
        self.git('init', '-q')
        self.git('config', 'user.name', 'CPU Fixture')
        self.git('config', 'user.email', 'fixture@example.invalid')
        (self.repo / '.gitignore').write_text('/state/\n/runs/\n/docs/kb/EXPERIMENT_LEDGER.tsv\n/docs/kb/DEAD_ENDS.md\n/hidden/\n')
        (self.repo / 'payload.txt').write_text('baseline\n')
        (self.repo / 'tools').mkdir()
        for name in ('vj_judge.py', 'vj_baseline_xfail.txt'):
            (self.repo / 'tools' / name).write_text('original\n')
        (self.repo / 'tools/privacy_audit.sh').write_text('exit 0\n')
        tests = self.repo / 'tests'
        tests.mkdir()
        (tests / 'bench_op_tiny.cpp').write_text('int main() { return 0; }\n')
        (self.repo / 'CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.16)\nproject(Fixture CXX)\n'
                                                'enable_testing()\nadd_test(NAME good COMMAND "${CMAKE_COMMAND}" -E true)\n'
                                                'add_executable(bench_op_tiny tests/bench_op_tiny.cpp)\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'CPU fixture')
        self.head = self.git('rev-parse', 'HEAD')
        self.spec = self.local / 'spec.json'
        self.spec.write_text(json.dumps(dict(id='fixture', objective='Reduce wall time without changing output.',
                                             metric='ms/emitted token', ceiling=9.0, tier=1,
                                             allowed_files=['payload.txt'])))

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.repo, text=True).strip()

    def run_loop(self, shell, *, iterations=1):
        return subprocess.run([sys.executable, str(TOOLS / 'vj_loop.py'), '--repo', str(self.repo),
                               '--tier', '1', '--task', str(self.spec), '--max-iters', str(iterations),
                               '--build-root', str(self.local / 'builds'), '--worker-cmd', shell],
                              cwd=self.repo, capture_output=True, text=True)

    def assert_clean(self):
        self.assertEqual(self.git('status', '--porcelain'), '')
        self.assertEqual(self.git('worktree', 'list', '--porcelain').count('worktree '), 1)

    def test_protected_edits_are_rejected_and_discarded(self):
        run = self.run_loop('printf bad > tools/vj_judge.py; printf bad > tools/vj_baseline_xfail.txt; git add tools')
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn('tools/vj_judge.py', run.stderr)
        self.assertIn('tools/vj_baseline_xfail.txt', run.stderr)
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.head)
        self.assertEqual((self.repo / 'tools/vj_judge.py').read_text(), 'original\n')
        self.assert_clean()

    def test_ignored_worktree_addition_is_not_an_allowlist_loophole(self):
        run = self.run_loop('mkdir hidden; touch hidden/forbidden')
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn('hidden/', run.stderr)
        self.assert_clean()

    def test_noop_pass_logs_real_judge_and_exports_views_without_dirtying_main(self):
        run = self.run_loop('test -s "$VJ_TASK_FILE" && test "$VJ_TASK_ID" = fixture')
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.head)
        with closing(sqlite3.connect(self.repo / 'state/vj_opt.db')) as db:
            self.assertEqual(db.execute('SELECT status,task_id,candidate_sha,parity_ok FROM runs').fetchall(),
                             [('PASS', 'fixture', self.head, None)])
        kb = self.repo / 'docs/kb'
        with (kb / 'EXPERIMENT_LEDGER.tsv').open() as stream:
            row, = csv.DictReader(stream, delimiter='\t')
            self.assertEqual(row['status'], 'PASS')
        self.assertIn('Recent measured dead ends', (kb / 'DEAD_ENDS.md').read_text())
        self.assert_clean()

    def test_pass_fast_forwards_only_the_allowed_file(self):
        spec = json.loads(self.spec.read_text())
        spec['judge'] = {'op': 'tests/bench_op_tiny.cpp'}
        self.spec.write_text(json.dumps(spec))
        run = self.run_loop('printf "candidate\n" > payload.txt')
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(self.git('rev-parse', 'HEAD^'), self.head)
        self.assertEqual(self.git('diff', '--name-only', 'HEAD^', 'HEAD'), 'payload.txt')
        self.assertEqual((self.repo / 'payload.txt').read_text(), 'candidate\n')
        self.assert_clean()

    def test_unmeasured_operator_tier_cannot_promote_an_edit(self):
        run = self.run_loop('printf bad > payload.txt')
        self.assertEqual(run.returncode, 4, run.stdout + run.stderr)
        self.assertIn('without an operator benchmark', run.stderr)
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.head)
        self.assert_clean()

    def test_pack_is_deterministic_between_two_and_four_kb(self):
        cmd = [sys.executable, str(TOOLS / 'vj_pack_task.py'), '--task', str(self.spec), '--repo', str(self.repo)]
        a, b = [self.local / name for name in ('a.md', 'b.md')]
        for path in (a, b):
            subprocess.run([*cmd, '--output', str(path)], cwd=self.repo, check=True)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertTrue(2048 <= a.stat().st_size <= 4096)
        self.assertIn('tools/vj_judge.py --tier 1 --task-id fixture', a.read_text())

    def test_raw_worker_applies_api_patch_only_to_allowed_file(self):
        task = self.repo / 'TASK.md'
        subprocess.run([sys.executable, str(TOOLS / 'vj_pack_task.py'), '--task', str(self.spec),
                        '--repo', str(self.repo), '--output', str(task)], check=True)
        seen = []
        answer = ['diff --git a/payload.txt b/payload.txt\n--- a/payload.txt\n+++ b/payload.txt\n'
                  '@@ -1 +1 @@\n-baseline\n+candidate\n']

        class Chat(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append((self.path, request))
                body = json.dumps({'choices': [{'message': {'content': answer[0]}}]}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        with HTTPServer(('127.0.0.1', 0), Chat) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                cmd = [sys.executable, str(TOOLS / 'vj_raw_worker.py'), '--base-url',
                       f'http://127.0.0.1:{server.server_port}/v1', '--model', 'test-model']
                good = subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True)
                answer[0] = ('--- a/tools/vj_judge.py\n+++ b/tools/vj_judge.py\n'
                             '@@ -1 +1 @@\n-original\n+forbidden\n')
                bad = subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True)
                diff = self.local / 'review.diff'
                diff.write_text('review payload\n')
                review = [*cmd, '--review-diff', str(diff), '--task-file', str(task)]
                answer[0] = 'ACCEPT'
                approved = subprocess.run(review, cwd=self.local, capture_output=True, text=True)
                answer[0] = 'REJECT: missing s_waitcnt'
                denied = subprocess.run(review, cwd=self.local, capture_output=True, text=True)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(approved.returncode, 0, approved.stderr)
        self.assertEqual(denied.returncode, 1, denied.stderr)
        self.assertEqual([(path, req['model']) for path, req in seen],
                         [('/v1/chat/completions', 'test-model')] * 4)
        self.assertIn('review payload', seen[-1][1]['messages'][1]['content'])
        self.assertIn('baseline', seen[0][1]['messages'][1]['content'])
        self.assertNotIn('tools/vj_judge.py\noriginal', seen[0][1]['messages'][1]['content'])
        self.assertEqual((self.repo / 'payload.txt').read_text(), 'candidate\n')
        self.assertEqual((self.repo / 'tools/vj_judge.py').read_text(), 'original\n')

    def test_plateau_uses_five_real_failed_attempts(self):
        run = self.run_loop('exit 7', iterations=7)
        self.assertEqual(run.returncode, 3, run.stdout + run.stderr)
        self.assertIn('plateau', run.stdout.lower())
        with closing(sqlite3.connect(self.repo / 'state/vj_opt.db')) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM runs WHERE status != 'PASS'").fetchone(), (5,))
        self.assert_clean()


    def test_autotune_is_deterministic_and_does_not_keep_rejected_points(self):
        from vj_autotune import coordinate_sweep

        calls = []

        def measure(candidate):
            calls.append(candidate.copy())
            key = tuple(candidate.values())
            return {(1, 1): 100.0, (2, 1): None, (3, 1): 80.0,
                    (3, 2): 79.5, (3, 3): 60.0}[key]

        choices = {'VJ_TUNE_A': (3, 2, 1), 'VJ_TUNE_B': (2, 1, 3)}
        result = coordinate_sweep({'VJ_TUNE_A': 1, 'VJ_TUNE_B': 1}, choices, measure)
        self.assertEqual(result, ({'VJ_TUNE_A': 3, 'VJ_TUNE_B': 3}, 100.0, 60.0))
        self.assertEqual([tuple(point.values()) for point in calls], [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)])

    def test_autotune_changes_only_the_explicit_integer_define(self):
        from vj_autotune import rewrite_defines

        source = b'#define VJ_TUNE_TILE 16u // retain comment\n#define VJ_TUNE_SKIP 32\n'
        changed, original = rewrite_defines(source, {'VJ_TUNE_TILE': 8})
        self.assertEqual(original, {'VJ_TUNE_TILE': 16})
        self.assertEqual(changed, source.replace(b'16u', b'8u'))
        for bad in (source + source, source.replace(b'16u', b'(16)'), source.replace(b'16u', b'16 + 1')):
            with self.assertRaises(ValueError):
                rewrite_defines(bad, {'VJ_TUNE_TILE': 8})

    def test_autotune_deadline_stops_compiler_subprocess(self):
        from vj_autotune import bounded_run  # pyright: ignore[reportMissingImports]

        output = self.local / 'late.txt'
        cmd = [sys.executable, '-c', 'import sys,time; from pathlib import Path; '
               'time.sleep(.4); Path(sys.argv[1]).touch()', str(output)]
        with self.assertRaises(subprocess.TimeoutExpired):
            bounded_run(cmd, self.repo, time.monotonic() + 0.1, capture=True)
        time.sleep(0.5)
        self.assertFalse(output.exists())

    def test_pack_all_frontier_specs(self):
        from vj_pack_task import load_task, task_markdown

        root = TOOLS.parent
        specs = sorted((root / 'docs/specs').glob('[0-9][0-9]_*.json'))
        self.assertEqual([path.name[:2] for path in specs], [f'{n:02d}' for n in range(9)])
        for path in specs:
            with self.subTest(spec=path.name):
                task = load_task(path, root)
                card = task_markdown(task, self.local / 'empty', root / 'docs/kb/DEAD_ENDS_SEED.md')
                self.assertTrue(2048 <= len(card.encode()) < 4096)
                self.assertIn('VEGAJET_MTP_K=0', card)
                self.assertIn('bit-exact', card)
                self.assertIn('Do NOT run full `ctest`', card)
                if path.name[:2] != '00':
                    # Fast Tier 2a metadata stays out of the final gate and the worker's command line.
                    self.assertTrue(task.test_regex and 'test_interp_hy4_tiny' in task.test_regex)
                    self.assertNotIn('--test-regex', ' '.join(task.judge_args) + card)


def load_tests(loader, suite, _pattern):
    # Keep Tier 2's existing entry point while separating independent fixtures.
    for module in ('test_vj_discovery', 'test_vj_loop_review'):
        suite.addTests(loader.loadTestsFromName(module))
    return suite

class StageLedger(unittest.TestCase):
    def test_stage_times_and_attempts_are_recorded(self):
        import vj_opt_store as store
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            store.record_stages(state, 'r1', {'build_isa_s': 12.25, 'review_s': 40.0})
            attempt = store.record_attempt(state, 't', 'w', 'abc', 'PASS', {'worker_s': 30.0, 'total_s': 95.5})
            with closing(sqlite3.connect(state / 'vj_opt.db')) as db:
                self.assertEqual(sorted(db.execute('SELECT stage, seconds FROM stage_times WHERE run_id=?', ('r1',))),
                                 [('build_isa_s', 12.25), ('review_s', 40.0)])
                row = db.execute('SELECT task_id, outcome, stages_json FROM loop_attempts WHERE attempt_id=?',
                                 (attempt,)).fetchone()
            self.assertEqual(row[:2], ('t', 'PASS'))
            self.assertEqual(json.loads(row[2]), {'total_s': 95.5, 'worker_s': 30.0})

    def test_xray_brief_reaches_the_task_card(self):
        import dataclasses
        from vj_loop import xray_brief_path
        from vj_pack_task import load_task, task_markdown
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            report = tmp / 'xray.json'
            report.write_text('{}')
            self.assertIsNone(xray_brief_path(report))
            brief = tmp / 'xray_brief.md'
            brief.write_text('# VegaJet X-Ray v4\nWall 90.1 ms; GPU 88.9 ms\n## Ranked evidence\n- LAUNCH_BOUND m1.x: 32.0 ms; d\n')
            self.assertEqual(xray_brief_path(report), brief.resolve())
            self.assertEqual(xray_brief_path(brief), brief.resolve())
            spec = sorted((TOOLS.parent / 'docs/specs').glob('02_*.json'))[0]
            task = dataclasses.replace(load_task(spec, TOOLS.parent), xray_brief=brief.resolve())
            card = task_markdown(task, tmp / 'state', tmp / 'seed.md')
            self.assertIn('LAUNCH_BOUND m1.x: 32.0 ms', card)
            self.assertNotIn('No trace supplied', card)


if __name__ == '__main__':
    unittest.main()
