#!/usr/bin/env python3
"""CPU-only integration tests for review and loop circuit breaker."""
import json
import os
import subprocess
import tempfile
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

    def two_stage_fixture(self, regex):
        with (self.repo / 'CMakeLists.txt').open('a') as cml:
            cml.write('add_test(NAME bad COMMAND "${CMAKE_COMMAND}" -E false)\n')
        self.git('commit', '-qam', 'one slow/broken case outside the targeted set')
        spec = json.loads(self.spec.read_text())
        spec['judge'] = {'test_regex': regex}
        self.spec.write_text(json.dumps(spec))
        return self.local / 'reviewed'

    def test_fast_tier2a_failure_skips_review_and_full_gates(self):
        marker = self.two_stage_fixture('^bad$')
        run = self.loop('printf "candidate\\n" > payload.txt', '--review-cmd', f'touch {marker}')
        self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
        self.assertIn('fast Tier 2a', run.stderr)
        self.assertFalse(marker.exists())
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(self.repo / 'state/vj_opt.db')) as db:
            rows = db.execute('SELECT task_id, status FROM runs ORDER BY rowid').fetchall()
        self.assertEqual(rows, [('fixture:fast', 'PARITY_FAIL'), ('fixture', 'PARITY_FAIL')])
        self.assert_clean()

    def test_fast_tier2a_runs_only_the_targeted_cases_before_full_gates(self):
        marker = self.two_stage_fixture('^good$')
        run = self.loop('printf "candidate\\n" > payload.txt', '--review-cmd', f'touch {marker}')
        self.assertIn('fast gates passed', run.stdout)
        # The full suite still includes the broken case, so the winner fails Tier 2b before review.
        self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
        self.assertFalse(marker.exists())
        self.assert_clean()

    def test_worker_timeout_rejects_the_attempt_and_moves_on(self):
        started = time.monotonic()
        run = self.loop('sleep 5', '--worker-timeout-sec', '0.5', iterations=2)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertEqual(run.stderr.count('worker exceeded --worker-timeout-sec=0.5'), 2)
        self.assertLess(time.monotonic() - started, 4.5)
        self.assert_clean()

    def test_tier1_escalation_needs_a_real_win_over_the_parent(self):
        import argparse
        import vj_loop  # pyright: ignore[reportMissingImports]
        task = argparse.Namespace(id='t', judge_args=('--op=gemv', '--op-arg=--quick'), test_regex=None)
        args = argparse.Namespace()
        for candidate_ms, expected in ((9.95, 3), (9.85, None)):
            with patch.object(vj_loop, 'fast_judge', return_value=(0, candidate_ms, '')) as judge, \
                    patch.object(vj_loop, 'log_rejection', side_effect=lambda *a: a[5]):
                self.assertEqual(vj_loop.fast_gates(args, task, None, None, None, None, 'p', ['core/a.cpp'], 10.0),
                                 expected)
            self.assertEqual(judge.call_args.args[7:], ('--tier', '1', '--op=gemv', '--op-arg=--quick'))
        with patch.object(vj_loop, 'fast_judge', return_value=(0, None, '')) as judge:
            vj_loop.fast_gates(args, task, None, None, None, None, 'p', ['ops/kernels/k.hip'], 10.0)
        self.assertEqual([call.args[7:9] for call in judge.call_args_list], [('--tier', '0'), ('--tier', '1')])

    def test_autotune_requires_a_gpu_operator_task(self):
        run = self.loop('true', '--autotune-knob', 'VJ_TUNE_A=1,2')
        self.assertEqual(run.returncode, 4, run.stdout + run.stderr)
        self.assertIn('requires a task judge.op', run.stderr)
        self.assert_clean()

    def test_loop_slots_keep_builds_beside_the_worktree_for_shared_ccache(self):
        import vj_loop
        cand = Path('/x/vj-loop/candidate/src')
        self.assertEqual(vj_loop.slot_build(cand, 'gpu'), Path('/x/vj-loop/candidate/build-gpu'))
        base = vj_loop.slot_peer(cand, 'baseline')
        self.assertEqual(base, Path('/x/vj-loop/baseline/src'))
        # Same relative path from every build tree to its sources -> identical compiler command lines.
        self.assertEqual(os.path.relpath(cand, vj_loop.slot_build(cand, 'gpu')),
                         os.path.relpath(base, vj_loop.slot_build(base, 'gpu')))

    def test_baseline_key_follows_toolchain_content_not_its_path(self):
        import vj_loop
        task = type('T', (), {'judge_args': ['--op=gemv']})()
        with tempfile.TemporaryDirectory() as tmp:
            hipcc = Path(tmp) / 'hipcc'
            hipcc.write_text('v1')
            cache = {'CMAKE_BUILD_TYPE': 'Release', 'VEGAJET_HIPCC': str(hipcc)}
            with patch('vj_loop.read_cache', return_value=cache):
                first = vj_loop.baseline_key(task, Path(tmp))
                hipcc.write_text('v2 upgraded in place')
                os.utime(hipcc, ns=(1, 2))
                second = vj_loop.baseline_key(task, Path(tmp))
            with patch('vj_loop.read_cache', side_effect=OSError):
                self.assertIsNone(vj_loop.baseline_key(task, Path(tmp)))
        self.assertTrue(first.startswith('tier1:'))
        self.assertNotEqual(first, second)

    def test_parent_baselines_are_cached_per_commit_and_gate_key(self):
        import vj_opt_store
        with tempfile.TemporaryDirectory() as tmp:
            state, sha = Path(tmp), 'a' * 40
            self.assertIsNone(vj_opt_store.cached_baseline(state, sha, 'tier1:k'))
            vj_opt_store.store_baseline(state, sha, 'tier1:k', 0.25)
            self.assertEqual(vj_opt_store.cached_baseline(state, sha, 'tier1:k'), 0.25)
            self.assertIsNone(vj_opt_store.cached_baseline(state, sha, 'tier1:other'))
            self.assertIsNone(vj_opt_store.cached_baseline(state, 'b' * 40, 'tier1:k'))
            with self.assertRaises(ValueError):
                vj_opt_store.store_baseline(state, 'abc', 'tier1:k', 1.0)
            with self.assertRaises(ValueError):
                vj_opt_store.store_baseline(state, sha, 'tier1:k', 0.0)

    def test_baseline_key_changes_with_the_rig_power_cap_or_clock(self):
        import argparse
        import vj_loop  # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof = root / 'hw_profile.json'
            prof.write_text('{"gpus": [{"mclk_mhz": 1140, "power_cap_w": 200}]}')
            dev = root / 'drm/card1/device'
            (dev / 'hwmon/hwmon3').mkdir(parents=True)
            (dev / 'hwmon/hwmon3/power1_cap').write_text('200000000\n')
            (dev / 'pp_dpm_mclk').write_text('0: 350Mhz \n1: 800Mhz \n2: 1140Mhz *\n')
            rig = vj_loop.rig_identity(root / 'drm', prof)
            self.assertIsNotNone(rig)
            display = root / 'drm/card4/device'
            display.mkdir(parents=True)
            self.assertIsNone(vj_loop.rig_identity(root / 'drm', prof))
            driver = root / 'platform/drivers/evdi'
            driver.mkdir(parents=True)
            (display / 'subsystem').symlink_to(root / 'platform')
            (display / 'driver').symlink_to(driver)
            self.assertEqual(vj_loop.rig_identity(root / 'drm', prof), rig)
            (dev / 'hwmon/hwmon3/power1_cap').write_text('150000000\n')
            self.assertNotEqual(vj_loop.rig_identity(root / 'drm', prof), rig)
            (dev / 'hwmon/hwmon3/power1_cap').write_text('200000000\n')
            (dev / 'pp_dpm_mclk').write_text('0: 350Mhz \n1: 800Mhz \n2: 1000Mhz *\n')
            self.assertNotEqual(vj_loop.rig_identity(root / 'drm', prof), rig)
            self.assertIsNone(vj_loop.rig_identity(root / 'drm', root / 'missing.json'))
            self.assertIsNone(vj_loop.rig_identity(root / 'nodrm', prof))
            task = argparse.Namespace(judge_args=('--op=gemv',))
            with patch.object(vj_loop, 'toolchain_identity', return_value={'clang': [1, 2]}):
                a = vj_loop.baseline_key(task, root, rig=['p', ['200000000', '2: 1140Mhz *']])
                b = vj_loop.baseline_key(task, root, rig=['p', ['200000000', '2: 1000Mhz *']])
                self.assertTrue(a and b and a != b)
                with patch.object(vj_loop, 'rig_identity', return_value=None):
                    self.assertIsNone(vj_loop.baseline_key(task, root))

    def test_autotune_forwards_exact_selector_to_inner_judge(self):
        import argparse
        import vj_loop  # pyright: ignore[reportMissingImports]
        import vj_autotune  # pyright: ignore[reportMissingImports]
        selector = '--op-arg=--shape=cols=512,experts=512,k=16,rows=1536,split_x=true,type=22,x_stride=2048'
        source = 'ops/kernels/vj_x.hip'
        module = self.repo / source
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text('#define VJ_TUNE_A 1\n')
        self.git('add', source)
        self.git('commit', '-m', 'test knob')
        task = argparse.Namespace(judge_args=('--op=moe_iq', selector), allowed=(source,))
        args = argparse.Namespace(autotune_knob=[('VJ_TUNE_A', (1, 2))], autotune_source=None, deadline=None)
        target = vj_loop.autotune_target(args, task)
        commands = []

        def capture(cmd, **kwargs):
            commands.append(cmd)
            raise RuntimeError('captured judge')

        with patch.object(vj_loop, 'configured'), patch.object(vj_loop, 'ninja'), \
                patch.object(vj_autotune, 'dependent_objects', return_value=[]), \
                patch.object(vj_autotune, 'bounded_run', return_value=(0, '')), \
                patch.object(vj_autotune.subprocess, 'run', side_effect=capture), \
                self.assertRaisesRegex(RuntimeError, 'captured judge'):
            vj_loop.autotune_step(args, task, self.repo, 'p', self.local, self.repo, self.local / 'b', target)
        self.assertEqual([arg for arg in commands[0] if arg.startswith('--op-arg=')], [selector])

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
        configured.assert_called_once_with(worktree, worktree.parent / 'build-gpu', cpu=False, configure=True)
        self.assertIn('bench_op_gemv', ninja.call_args.args)
        sweep = tune.call_args.args[0]
        self.assertEqual((sweep.repo, sweep.isa_build, sweep.runs_dir, sweep.op, sweep.source),
                         (worktree, worktree.parent / 'build-gpu', builds / 'autotune', 'gemv', 'ops/kernels/vj_x.hip'))
        self.assertLess(sweep.max_seconds, 20)


if __name__ == '__main__':
    unittest.main()
