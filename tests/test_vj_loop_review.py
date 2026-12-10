#!/usr/bin/env python3
"""CPU-only integration tests for review and loop circuit breaker."""
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import test_vj_opt_harness as fixture
TOOLS = fixture.TOOLS


class ReviewLoop(unittest.TestCase):
    local: Path
    repo: Path
    spec: Path
    git = fixture.Harness.git
    assert_clean = fixture.Harness.assert_clean

    def loop(self, worker, *extra):
        return subprocess.run([sys.executable, str(TOOLS / 'vj_loop.py'), '--repo', str(self.repo),
            '--task', str(self.spec), '--tier', '2', '--max-iters', '1',
            '--build-root', str(self.local / 'builds'), '--worker-cmd', worker, *extra],
            cwd=self.repo, capture_output=True, text=True, timeout=30)

    def setUp(self):
        fixture.Harness.setUp(self)
        spec = json.loads(self.spec.read_text())
        spec['tier'] = 2
        self.spec.write_text(json.dumps(spec))

    def test_review_receives_exact_diff_and_bootstrap_archives_without_promoting(self):
        review = ('test -s "$VJ_TASK_FILE" && grep -q "^+candidate$" "$VJ_DIFF_FILE" && '
                  f'cp "$VJ_DIFF_FILE" {self.local / "reviewed.diff"} && cmp -s "$VJ_DIFF_FILE" -')
        run = self.loop('printf "candidate\\n" > payload.txt', '--review-cmd', review, '--no-promote')
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.head)
        paths = list((self.repo / 'runs').rglob('*.diff'))
        self.assertEqual(len(paths), 1)
        self.assertIn('+candidate\n', paths[0].read_text())
        self.assertEqual(paths[0].read_bytes(), (self.local / 'reviewed.diff').read_bytes())
        self.assertIn(str(paths[0]), run.stdout)
        self.assert_clean()

    def test_archive_only_cannot_promote(self):
        spec = json.loads(self.spec.read_text())
        spec['archive_only'] = True
        self.spec.write_text(json.dumps(spec))
        run = self.loop('exit 99', '--review-cmd', 'exit 1')
        self.assertEqual(run.returncode, 4, run.stdout + run.stderr)
        self.assertIn('archive-only task requires --no-promote', run.stderr)
        self.assert_clean()

    def test_failed_local_gate_does_not_run_reviewer(self):
        cmake = self.repo / 'CMakeLists.txt'
        cmake.write_text(cmake.read_text().replace('-E true', '-E false'))
        self.git('add', 'CMakeLists.txt')
        self.git('commit', '-qm', 'failing prerequisite')
        self.head = self.git('rev-parse', 'HEAD')
        marker = self.local / 'review-ran'
        run = self.loop('printf "candidate\\n" > payload.txt', '--review-cmd', f'touch {marker}')
        self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertFalse(marker.exists())
        self.assert_clean()

    def test_review_rejects_candidate(self):
        run = self.loop('printf "candidate\\n" > payload.txt', '--review-cmd', 'exit 1')
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn('reviewer rejected', run.stderr)
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.head)
        self.assert_clean()

    def test_tier3_reviewer_rejection_never_enters_production_rig(self):
        import vj_judge  # pyright: ignore[reportMissingImports]  # tools added by fixture

        calls = []
        card = self.local / 'review-task.md'
        card.write_text('exact task card\n')
        with patch('vj_judge.tier_isa', side_effect=lambda ctx: calls.append('isa')), \
             patch('vj_judge.tier_op', side_effect=lambda ctx: calls.append('op')), \
             patch('vj_judge.tier_smoke', side_effect=lambda ctx, include_model: calls.append('smoke')), \
             patch('vj_judge_rig.evaluate') as rig:
            rc = vj_judge.main(['--repo', str(self.repo), '--tier', '3', '--promotion',
                                '--state-dir', str(self.local / 'judge-state'), '--kb-dir', str(self.local / 'kb'),
                                '--review-task', str(card), '--review-cmd', 'exit 9',
                                '--wall-deadline', str(time.monotonic() + 10)])
        self.assertEqual(rc, 1)
        self.assertEqual(calls, ['isa', 'smoke', 'op'])
        rig.assert_not_called()

    def test_wall_deadline_kills_worker_and_children(self):
        marker = self.local / 'orphan'
        start = time.monotonic()
        run = self.loop(f'(sleep 2; touch {marker}) & wait', '--max-wall-min', '0.003')
        self.assertEqual(run.returncode, 4, run.stdout + run.stderr)
        self.assertLess(time.monotonic() - start, 1.8)
        time.sleep(2.1)
        self.assertFalse(marker.exists())
        self.assert_clean()

    def test_deadline_kills_review_process(self):
        marker = self.local / 'late-review'
        entered = self.local / 'review-started'
        started = time.monotonic()
        run = self.loop('printf "candidate\\n" > payload.txt', '--max-wall-min', '0.04',
                        '--review-cmd', f'touch {entered}; (sleep 4; touch {marker}) & wait')
        self.assertEqual(run.returncode, 4, run.stdout + run.stderr)
        self.assertTrue(entered.exists(), run.stdout + run.stderr)
        self.assertLess(time.monotonic() - started, 3.5)
        time.sleep(2)
        self.assertFalse(marker.exists())
        self.assert_clean()


if __name__ == '__main__':
    unittest.main()
