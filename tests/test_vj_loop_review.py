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

    def loop(self, worker, *extra, iterations=1):
        return subprocess.run([sys.executable, str(TOOLS / 'vj_loop.py'), '--repo', str(self.repo),
            '--task', str(self.spec), '--tier', '2', '--max-iters', str(iterations),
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
        run = self.loop('printf "candidate\\n" > payload.txt', '--review-cmd', review, '--no-promote',
                        iterations=3)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.head)
        paths = list((self.repo / 'runs').rglob('*.diff'))
        self.assertEqual(len(paths), 1)
        self.assertIn('+candidate\n', paths[0].read_text())
        self.assertEqual(paths[0].read_bytes(), (self.local / 'reviewed.diff').read_bytes())
        self.assertIn(str(paths[0]), run.stdout)
        self.assertEqual(run.stdout.count('archived candidate diff'), 1)  # stops after the archived pass
        self.assert_clean()

    def test_no_promote_does_not_archive_a_no_op_worker(self):
        run = self.loop('true', '--review-cmd', 'exit 0', '--no-promote', iterations=2)
        self.assertEqual(run.returncode, 3, run.stdout + run.stderr)
        self.assertEqual(run.stderr.count('worker produced no changes'), 2)
        self.assertFalse(list((self.repo / 'runs').rglob('*.diff')) if (self.repo / 'runs').exists() else [])
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.head)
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

    def test_loop_selects_next_spec_and_honours_attestation(self):
        specs = self.repo / 'docs/specs'
        specs.mkdir(parents=True)
        (specs / 'fixture.json').write_text(self.spec.read_text())
        self.git('add', 'docs')
        self.git('commit', '-qm', 'queue')
        command = [sys.executable, str(TOOLS / 'vj_loop.py'), '--repo', str(self.repo), '--max-iters', '1',
                   '--build-root', str(self.local / 'builds'), '--worker-cmd', 'test "$VJ_TASK_ID" = fixture']
        run = subprocess.run(command, cwd=self.repo, capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('selected spec fixture', run.stdout)
        subprocess.run([sys.executable, str(TOOLS / 'vj_orchestrate.py'), '--repo', str(self.repo),
                        '--completed', 'fixture'], check=True, capture_output=True)
        run = subprocess.run(command, cwd=self.repo, capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 4, run.stdout + run.stderr)
        self.assertIn('no eligible spec', run.stderr)
        self.assert_clean()

    def test_autotune_requires_a_gpu_operator_task(self):
        run = self.loop('true', '--autotune-knob', 'VJ_TUNE_A=1,2')
        self.assertEqual(run.returncode, 4, run.stdout + run.stderr)
        self.assertIn('requires a task judge.op', run.stderr)
        self.assert_clean()

    def test_autotune_step_sweeps_inside_the_candidate_worktree(self):
        import argparse
        import vj_loop  # pyright: ignore[reportMissingImports]
        task = argparse.Namespace(judge_args=('--op=gemv',), allowed=('ops/kernels/vj_x.hip', 'core/a.cpp'))
        args = argparse.Namespace(autotune_knob=[('VJ_TUNE_A', (1, 2))], autotune_source=None, deadline=None)
        target = vj_loop.autotune_target(args, task)
        self.assertEqual(target, ('gemv', 'ops/kernels/vj_x.hip'))
        builds, worktree = self.local / 'b', self.local / 'wt'
        with patch.object(vj_loop, 'configured') as configured, patch.object(vj_loop, 'ninja') as ninja, \
                patch.object(vj_loop, 'tune', return_value=3) as tune:
            self.assertIsNone(vj_loop.autotune_step(args, task, self.repo, 'p', self.local, worktree, builds, target))
        configured.assert_called_once_with(worktree, builds / 'gpu', cpu=False, configure=True)
        self.assertIn('bench_op_gemv', ninja.call_args.args)
        sweep = tune.call_args.args[0]
        self.assertEqual((sweep.repo, sweep.isa_build, sweep.runs_dir, sweep.op, sweep.source),
                         (worktree, builds / 'gpu', builds / 'autotune', 'gemv', 'ops/kernels/vj_x.hip'))
        self.assertLess(sweep.max_seconds, 20)


if __name__ == '__main__':
    unittest.main()
