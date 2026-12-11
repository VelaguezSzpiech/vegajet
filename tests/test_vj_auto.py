import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('vj_auto', ROOT / 'tools/vj_auto.py')
auto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)


def row(**kw):
    return dict(op='vm_ops', shape={'opcode': 'GemvQ8Dp4a'}, wasted_ms=3,
                wall_share=.2, hbm_fraction=.5, spec='auto.json', **kw)


class AutoTests(unittest.TestCase):
    def test_dry_run_never_executes_or_creates_output(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'not-created'
            with patch.object(auto.subprocess, 'run', side_effect=AssertionError('executed')), redirect_stdout(io.StringIO()) as text:
                rc = auto.main(['--model', 'fixture-model', '--out-dir', str(out), '--dry-run'])
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())
            self.assertIn('--warm-screen', text.getvalue())
            self.assertIn('--certify-only', text.getvalue())

    def test_calibrated_tp_shared_by_plan_capture_and_cold(self):
        with tempfile.TemporaryDirectory() as d:
            profile = Path(d) / 'profile.json'
            profile.write_text(json.dumps({'gpus': [{}, {}, {}]}))
            with patch.dict(os.environ, {'VEGAJET_HW_PROFILE': str(profile), 'VJ_WORKER': 'private command'}), \
                    redirect_stdout(io.StringIO()) as text:
                self.assertEqual(auto.main(['--model', 'fixture-model', '--dry-run']), 0)
            self.assertEqual(text.getvalue().count('--tp 3'), 4)
            self.assertIn('VJ_PLAN_AUDIT_JSON=', text.getvalue())
            self.assertNotIn('private command', text.getvalue())

    def test_unsupported_rows_are_reported_but_supported_progress(self):
        unsupported = dict(op=None, shape={'opcode': 'other'}, wasted_ms=8, wall_share=.3, hbm_fraction=None, spec=None)
        with redirect_stdout(io.StringIO()) as text:
            self.assertEqual([x['spec'] for x in auto.eligible_shapes({'shapes': [unsupported, row()]})], ['auto.json'])
        self.assertIn('unsupported', text.getvalue().lower())

    def test_thresholds_and_malformed_data(self):
        base = row()
        rows = [dict(base, wall_share=.01, hbm_fraction=.849), dict(base, wall_share=.009),
                dict(base, hbm_fraction=.85)]
        self.assertEqual(len(auto.eligible_shapes({'shapes': rows})), 1)
        for rows in ([], [dict(base, wall_share=float('nan'))], [dict(base, hbm_fraction=2)]):
            with self.assertRaises(ValueError):
                auto.eligible_shapes({'shapes': rows})

    def test_no_win_uses_same_head_certify_only(self):
        args = auto.parser().parse_args(['--model', 'fixture-model'])
        args.isa_build = Path('candidate')
        cmd = auto.cold_command(args, 'head', Path('baseline-src'), Path('baseline-build'), no_win=True)
        self.assertIn('--certify-only', cmd)
        self.assertEqual(cmd[cmd.index('--parent-sha') + 1], 'head')
        self.assertIn('--configure', cmd)
        self.assertTrue(args.prompt)
        self.assertNotIn('--certify-only', auto.cold_command(args, 'old', Path('src'), Path('build'), False))

    def test_real_xray_replay_produces_selected_packable_card(self):
        from test_vj_xray_shapes import m1, sample
        from test_vj_xray import write_trace
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            raw = d / 'raw.jsonl'
            write_trace(raw, [dict(type='meta', tp=2), m1(0),
                sample(0, 0, 0, 3, dict(rows=4096, cols=3072, format='q8'), 3000, 800_000_000),
                sample(0, 1, 0, 3, dict(rows=4096, cols=3072, format='q8'), 2500, 800_000_000),
                dict(type='summary', tokens=[1, 2], completion_tokens=2)])
            proc = subprocess.run([sys.executable, str(ROOT/'tools/vj_xray.py'), 'analyze', str(raw),
                '--out-json', str(d/'xray.json'), '--emit-specs', str(d/'specs'), '--card-bw', '800', '900'],
                text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            selected = auto.eligible_shapes(json.loads((d/'xray_shapes.json').read_text()))
            self.assertEqual(len(selected), 1)
            card = json.loads((d/'specs'/selected[0]['spec']).read_text())
            self.assertEqual(card['judge']['op'], 'vm_ops')
            self.assertTrue(card['judge']['op_arg'])

    def lifecycle(self, wins, block=False, rejects=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model'
            model.touch()
            output = root / 'output'
            calls, builds = [], []
            heads = iter(['original'] * 11 if rejects else (['original', 'winner', 'winner'] if wins else ['original']))
            def git(*args):
                self.assertEqual(args, ('rev-parse', 'HEAD'))
                return next(heads)
            def setup(a):
                a.out_dir.mkdir()
                return 'original'
            def invoke(cmd):
                calls.append(cmd)
                if 'plan' in cmd:
                    (output/'plan_audit.json').write_text('{"findings": []}')
                    return 4 if block else 0
                if 'run' in cmd:
                    scan = Path(cmd[cmd.index('--out-dir') + 1])
                    (scan/'specs').mkdir(parents=True)
                    (scan/'specs/auto.json').write_text(json.dumps({'id':'auto', 'tier':3, 'judge': {'op':'vm_ops'}}))
                    r = row()
                    if (not wins and not rejects) or scan.name.endswith('0001'):
                        r['wall_share'] = .001
                    (scan/'xray_shapes.json').write_text(json.dumps({'shapes':[r]}))
                if '--warm-screen' in cmd and rejects:
                    return 3
                return 0
            with patch.object(auto, 'setup', side_effect=setup), patch.object(auto, 'build_production', side_effect=builds.append), \
                 patch.object(auto, 'check_checkout'), patch.object(auto, 'git', side_effect=git), patch.object(auto, 'invoke', side_effect=invoke):
                rc = auto.main(['--model', str(model), '--out-dir', str(output), '--worker-cmd', 'worker', '--review-cmd', 'review'])
            return rc, calls, builds

    def test_promotion_rebuilds_refreshes_and_cold_certifies_against_original(self):
        rc, calls, builds = self.lifecycle(True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(builds), 2)
        self.assertEqual(sum('run' in c for c in calls), 2)
        judge = next(c for c in calls if '--tier' in c)
        self.assertEqual(judge[judge.index('--parent-sha')+1], 'original')
        self.assertNotIn('--certify-only', judge)
        self.assertNotIn('--warm-hsaco', judge)

    def test_no_win_certifies_only_and_cleans_baseline(self):
        rc, calls, builds = self.lifecycle(False)
        self.assertEqual(rc, 0)
        judge = next(c for c in calls if '--tier' in c)
        self.assertIn('--certify-only', judge)
        self.assertEqual(judge[judge.index('--parent-sha')+1], 'original')
        self.assertEqual(calls[-1][3:5], ['worktree', 'remove'])

    def test_five_rejections_move_on_to_no_win_certification(self):
        rc, calls, _ = self.lifecycle(False, rejects=True)
        self.assertEqual(rc, 0)
        self.assertEqual(sum('--warm-screen' in c for c in calls), 5)
        judge = next(c for c in calls if '--tier' in c)
        self.assertIn('--certify-only', judge)

    def test_plan_failure_stops_before_scan_and_certification(self):
        rc, calls, _ = self.lifecycle(False, block=True)
        self.assertEqual(rc, 4)
        self.assertFalse(any('run' in c or '--tier' in c for c in calls))


if __name__ == '__main__':
    unittest.main()
