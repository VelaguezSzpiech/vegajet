"""Offline factory judge regression tests; never acquire a GPU lease."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_vj_loop_review as loop_fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import vj_judge  # pyright: ignore[reportMissingImports]


class FactoryJudge(unittest.TestCase):
    def test_ctest_uses_cpu_cli_and_separates_skips(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp)
            cli = build / 'vegajet'
            cli.touch(mode=0o755)
            ctx = SimpleNamespace(root=vj_judge.ROOT, args=SimpleNamespace(jobs=2), feedback={})
            result = subprocess.CompletedProcess([], 0,
                '100% tests passed, 0 tests failed out of 3\n\t2 - optional (Skipped)\n', '')
            with patch.object(vj_judge, 'run_process', return_value=result) as run:
                vj_judge.run_ctest(ctx, build)
            env = run.call_args.kwargs['env']
            self.assertEqual(env.get('VJ_TEST_SETUP_CLI'), str(cli))
            self.assertEqual(ctx.feedback['tier2']['skipped_tests'], ['optional'])
            self.assertEqual(ctx.feedback['tier2']['passed_count'], 2)

    def test_from_xray_requires_supported_coverage_before_touching_builds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'xray_shapes.json'
            path.write_text(json.dumps({'shapes': [{'op': None, 'shape': {}}]}))
            with patch.object(vj_judge, 'configured') as configure, contextlib.redirect_stderr(io.StringIO()):
                rc = vj_judge.main(['--tier', '1', '--from-xray', str(path),
                                    '--state-dir', str(Path(tmp) / 'state'), '--kb-dir', tmp])
            self.assertEqual(rc, vj_judge.ENV_BLOCKER)
            configure.assert_not_called()
            feedback = json.loads((Path(tmp) / 'state/judge_feedback.json').read_text())
            self.assertIn('no supported', feedback['reason'])

    def test_from_xray_dispatches_distinct_shapes_by_impact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'xray_shapes.json'
            high = {'op': 'latent_attn', 'shape': {'M': 1, 'opcode': 'LatentAttention', 'tokens': 128, 'heads': 32},
                    'tier1_filter': {'tokens': 128, 'heads': 32}, 'wasted_ms': 4}
            low = {'op': 'vm_ops', 'shape': {'case': 'add'}, 'wasted_ms': 2}
            ignored = dict(high, tier1_filter=None)
            path.write_text(json.dumps({'shapes': [low, high, high, ignored]}))
            args = vj_judge.parser().parse_args(['--tier', '1', '--from-xray', str(path)])
            ctx = vj_judge.Context(args)
            with patch.object(vj_judge, 'measure_operator') as measure:
                vj_judge.tier_op(ctx)
            self.assertEqual([call.args[1:] for call in measure.call_args_list], [
                (Path('latent_attn'), ['--shape=heads=32,tokens=128'], high['tier1_filter']),
                (Path('vm_ops'), ['--shape=case=add'], low['shape']),
            ])

    def test_operator_rejection_retains_measured_summary(self):
        evidence = {}
        summary = dict(op='vm_ops', shapes=[{'case': 'add', 'median_us': 3, 'hbm_gbps': 4, 'eff_pct': 1}],
                       median_us=3, hbm_gbps=4, eff_pct=1, oracle_ok=False)
        with self.assertRaisesRegex(vj_judge.Reject, 'oracle_ok'):
            vj_judge.parse_op_summary(json.dumps(summary), 'vm_ops', evidence=evidence)
        self.assertEqual(evidence['candidate'], summary)

    def test_from_xray_rejects_bench_ignoring_the_filter(self):
        summary = dict(op='vm_ops', shapes=[dict(case='wrong', median_us=3, hbm_gbps=4, eff_pct=1)],
                       median_us=3, hbm_gbps=4, eff_pct=1, vgprs=40, text_bytes=500, oracle_ok=True,
                       determinism_ok=True, staleness_ok=True, sync_ok=True, physics_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'xray_shapes.json'
            path.write_text(json.dumps({'shapes': [dict(op='vm_ops', shape={'case': 'requested'}, wasted_ms=2)]}))
            state = Path(tmp) / 'state'
            real_run = subprocess.run

            def no_gpu(command, **kwargs):
                if command[0] != 'offline-fake-queue':
                    return real_run(command, **kwargs)
                config = json.loads(Path(command[-1]).read_text())
                self.assertEqual(config['journal_since'], '@1767258000')
                self.assertEqual(config['cmd'][-1], '--shape=case=requested')
                return subprocess.CompletedProcess(command, 0, json.dumps(summary), '')

            with (patch.object(vj_judge, 'configured', return_value={}), patch.object(vj_judge, 'ninja'),
                  patch('vj_judge_rig._journal_start', None), patch('vj_judge_rig.Health') as health,
                  patch('vj_judge_rig.kernel_log', return_value=False) as journal,
                  patch('vj_judge_rig.queue_command', side_effect=lambda r, t, cmd: [
                      'offline-fake-queue', cmd[-1]]), patch.object(subprocess, 'run', side_effect=no_gpu),
                  contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO())):
                health.return_value.journal_since = '@1767258000'
                rc = vj_judge.main(['--tier', '1', '--from-xray', str(path), '--state-dir', str(state), '--kb-dir', tmp])
                journal.assert_called_once()
                self.assertEqual(journal.call_args.args[0], health.return_value.journal_since)
                self.assertEqual(journal.call_args.args[1].name, 'final.kernel.log')
            feedback = json.loads((state / 'judge_feedback.json').read_text())
            self.assertEqual(rc, vj_judge.PARITY_FAIL)
            self.assertEqual(feedback['failed_stage'], 'tier1_s')
            self.assertEqual(feedback['evidence']['tier1'][0]['candidate']['shapes'], summary['shapes'])

    def test_isa_feedback_matches_named_objects_and_keeps_failures(self):
        from vj_judge_feedback import isa_evidence, differences  # pyright: ignore[reportMissingImports]
        def result(vgpr, lds):
            return isa_evidence(
                f'hsaco gate FAIL: build/a.hsaco | 2 kernels, 0 waived, max vgpr_count={vgpr}, '
                'max sgpr_spills=0, max code=512 B, 0 B spill\n',
                'FATAL: hsaco gate: private_segment=32 [build/a.hsaco]\n',
                f'other/a.hsaco: FAIL kernels=2 instructions=80 text=640 B lds_dword={lds}\n')
        base, cand = result(40, 0), result(44, 1)
        self.assertEqual(cand['a.hsaco']['lds_dword_loads'], 1)
        self.assertIn('private_segment=32', str(cand['a.hsaco']['findings']))
        self.assertEqual(differences(base['a.hsaco'], cand['a.hsaco'])['vgprs'], 4)

    def test_operator_delta_does_not_invent_mlp(self):
        from vj_judge_feedback import operator_differences  # pyright: ignore[reportMissingImports]
        self.assertEqual(operator_differences({'hbm_gbps': 123, 'mlp_pct': 42}, {'hbm_gbps': 145}), {'hbm_gbps': 22})
        self.assertEqual(operator_differences({'hbm_gbps': 123, 'mlp_pct': 42}, {'hbm_gbps': 145, 'mlp_pct': 46}),
                         {'hbm_gbps': 22, 'mlp_pct': 4})

    def test_operator_shape_deltas_match_dimensions_not_row_order(self):
        from vj_judge_feedback import attach_operator_delta  # pyright: ignore[reportMissingImports]
        base = {'shapes': [{'heads': 6, 'hbm_gbps': 100, 'mlp_pct': 40, 'digest': 'a'},
                           {'heads': 8, 'hbm_gbps': 190, 'digest': 'b'}]}
        entry: dict = {'candidate': {'shapes': [{'heads': 8, 'hbm_gbps': 210, 'digest': 'b'},
                                                {'heads': 6, 'hbm_gbps': 110, 'mlp_pct': 48, 'digest': 'c'}]}}
        attach_operator_delta(entry, base)
        row, = [row for row in entry['shape_deltas'] if row['shape']['heads'] == 6]
        self.assertEqual(row['delta'], {'hbm_gbps': 10, 'mlp_pct': 8})
        self.assertFalse(row['digest_equal'])

    def test_ccache_common_base_includes_primary_source_volume(self):
        with patch.object(vj_judge, 'ROOT', Path('/data/bulk/slot')), patch.object(vj_judge.shutil, 'which', return_value='ccache'):
            settings = {'DEV_BULK': '/data/bulk', 'DEV_ROOT': '/data/dev'}
            env = vj_judge.ccache_env(settings)
            self.assertEqual(env['CCACHE_BASEDIR'], '/data')
            self.assertEqual(env['CCACHE_NOHASHDIR'], '1')


class FactoryRetry(unittest.TestCase):
    local: Path
    spec: Path
    setUp = loop_fixture.ReviewLoop.setUp
    git = loop_fixture.ReviewLoop.git
    loop = loop_fixture.ReviewLoop.loop
    two_stage_fixture = loop_fixture.ReviewLoop.two_stage_fixture

    def test_ctest_failure_is_injected_into_next_worker_card(self):
        self.two_stage_fixture('^bad$')
        card = self.local / 'previous-card'
        run = self.loop(f'cp TASK.md "{card}"; printf "candidate\\n" > payload.txt', iterations=2)
        self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
        text = card.read_text()
        self.assertIn('Previous attempt: judge evidence', text)
        self.assertIn('"failed_tests": [', text)
        self.assertIn('"bad"', text)

    def test_review_cache_reuses_only_an_exact_previous_pass(self):
        count = self.local / 'review-count'
        reviewer = f'printf x >> "{count}"; cmp -s "$VJ_DIFF_FILE" -'
        cmd = ('printf "candidate\\n" > payload.txt', '--review-cmd', reviewer, '--no-promote', '--review-cache')
        for _ in range(2):
            run = self.loop(*cmd)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(count.read_text(), 'x')
        spec = json.loads(self.spec.read_text())
        spec['objective'] += ' Different review contract.'
        self.spec.write_text(json.dumps(spec))
        run = self.loop(*cmd)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(count.read_text(), 'xx')
