"""CPU replay of the bounded parity diagnostics and certification gate."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import vj_judge_rig as rig
from vj_judge import Reject


class RigFeedback(unittest.TestCase):
    def test_capture_is_monitored_and_preserves_profile_environment(self):
        import json
        import os
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / 'capture.json'
            since = '@1767258000'
            config.write_text(json.dumps(dict(cmd=['engine'], timeout=890, xray=True, journal_since=since,
                                              lease_deadline=rig.time.monotonic() + 900)))
            config.with_suffix('.stdout').write_text('')
            with patch.dict(os.environ, {'VJ_XRAY_JSON': 'trace', 'VJ_VM_OP_PROFILE': '1', 'GPUQ_TOKEN': 'mock-only'}), \
                    patch.object(rig, 'supervisor_chain', return_value=()), patch.object(rig, '_journal_start', None), patch.object(rig, 'Health') as health, \
                    patch.object(rig, 'kernel_log', return_value=False) as journal, \
                    patch.object(rig, 'monitored', return_value=(0, '')) as monitor:
                health.return_value.journal_since = '@1767258060'
                self.assertEqual(rig.operator_worker(config), 0)
                journal.assert_called_once_with(since, config.with_suffix('.preflight.kernel.log'))
                self.assertEqual(monitor.call_args.args[3].journal_since, since)
                self.assertEqual(monitor.call_args.args[1].get('VJ_XRAY_JSON'), 'trace')
                self.assertEqual(monitor.call_args.args[1].get('VJ_VM_OP_PROFILE'), '1')

    def test_exact_token_difference(self):
        self.assertEqual(rig.token_delta([2, 4], [2, 5]), {'index': 1, 'expected': 4, 'actual': 5})
        self.assertEqual(rig.token_delta([2], [2, 5]), {'index': 1, 'expected': None, 'actual': 5})
        self.assertIsNone(rig.token_delta([2], [2]))

    def test_trace_first_mismatch_and_absence(self):
        a = '[vj-parity] 3 0 0 1 gemv 4 1234\n[vj-parity] 3 1 0 2 norm 8 5678\n'
        self.assertIsNone(rig.trace_delta(a, a))
        delta = rig.trace_delta(a, a.replace('5678', '5679'))
        self.assertEqual(delta['launch'], 1)
        self.assertEqual(delta['rank'], 0)
        self.assertEqual(delta['kernel'], 'norm')
        with self.assertRaises(Reject):
            rig.trace_delta('', '')

    def test_certification_cannot_promote_or_compare_changes(self):
        args = SimpleNamespace(tier=3, warm_hsaco=False, promotion=False, certify_only=True)
        ctx = SimpleNamespace(args=args, changed=set(), fields={'parent_sha': 'a', 'candidate_sha': 'a'})
        rig.check_certification(ctx)
        for field in ('promotion', 'warm_hsaco'):
            setattr(args, field, True)
            with self.assertRaises(Reject):
                rig.check_certification(ctx)
            setattr(args, field, False)
        ctx.changed.add('core/a.cpp')
        with self.assertRaises(Reject):
            rig.check_certification(ctx)
        ctx.changed.clear()
        ctx.fields['candidate_sha'] = 'b'
        with self.assertRaises(Reject):
            rig.check_certification(ctx)
