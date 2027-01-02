#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the canary comparator offline. Never launch an engine.

Use two captured serial request streams as inputs to a synthetic *parser*
fixture in memory. The fixture is never written out as a native run.
"""
import argparse
import contextlib
import io
import subprocess
import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canary_slots as probe  # noqa: E402


def interleave(refs, stream):
    serial = {}
    widths = len(refs)
    result = [f'PRIVATE_MODE slots={widths} replicated=1 draft_loaded=1 speculation=0 serving=0\n']
    for name, lines in zip(refs, stream):
        original = probe.parse_line(lines[0])[1]['case']
        serial[name] = [row.replace(f'case={original}', f'case={name}') for row in lines]
        result.append(serial[name].pop(0))
    for m, name in reversed(list(enumerate(refs))):
        q = serial[name]
        result.append(q.pop(0))
        while 'phase=reader' in q[0]:
            result.append(q.pop(0))
        result.append(f'PRIVATE_PREFILL row={m} tokens={probe.CASES[name]} prompt_us=100 copied={int(m != 0)}\n')
    count = probe.BUDGET
    for _ in range(count):
        for q in serial.values():
            result.append(q.pop(0))
            while 'phase=verify' in q[0]:
                result.append(q.pop(0))
    result.append('PRIVATE_BATCH slots=2 context=262144 format=0 target_only=1 prefill_serial=1 '
                  f'common_steps={count} first_us=100.000 last_us={count*100}.000\n')
    for i in range(count):
        result.append(f'PRIVATE_STEP i={i} slots=2 start_us={i*100+10}.000 end_us={i*100+100}.000\n')
    for m, (name, q) in enumerate(serial.items()):
        end, = q
        result.append(end)
        ids = ','.join(str(row['id']) for row in refs[name][0]['rows'])
        result.append(f'PRIVATE_RESULT case={name} slot={m} prompt={probe.CASES[name]} count={count} ids={ids}\n')
    return result


class Comparator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = ARGS.root.absolute()
        cls.model = ARGS.model.absolute()
        cls.paths, cls.kernels = probe.preflight(cls.root, cls.model)
        cls.refs, cls.streams, cls.loaded = probe.controls(cls.root, cls.kernels)
        cls.lines = interleave(cls.refs, cls.streams[0])

    def test_mode_is_checked_by_broker_without_private_files(self):
        self.assertNotIn(Path('/var/lib/gpuq/HOLD'), probe.STOP)
        good = b'{"mode":"managed","jobs":[]}'
        with patch.object(probe, 'STOP', []), patch.object(probe.subprocess, 'check_output') as broker:
            broker.return_value = good
            probe.no_stop()
            broker.assert_called_once_with(['/usr/local/bin/gpuq', 'status', '--json'],
                                           timeout=2, stdin=subprocess.DEVNULL)
            for value in (b'{', b'null', b'{}', b'{"mode":"managed"}', b'[]',
                          b'{"mode":"closed: HOLD: safety latch","jobs":[]}',
                          b'{"mode":"closed","mode":"managed","jobs":[]}',
                          b'{"mode":"managed","jobs":null}', b'{"mode":"managed","jobs":[NaN]}'):
                broker.return_value = value
                with self.subTest(value=value), self.assertRaises(probe.AdmissionStopped):
                    probe.no_stop()
            for exc in (PermissionError(), subprocess.TimeoutExpired('fixture', 2),
                        subprocess.CalledProcessError(75, 'fixture')):
                broker.side_effect = exc
                with self.assertRaises(probe.AdmissionStopped):
                    probe.no_stop()
        with patch.object(probe, 'STOP', [Mock()]), patch.object(probe.subprocess, 'check_output') as broker:
            for fault in (None, PermissionError()):
                probe.STOP[0].lstat.side_effect = fault
                with self.assertRaises(probe.AdmissionStopped):
                    probe.no_stop()
            broker.assert_not_called()

    def test_in_memory_only(self):
        report = {}
        self.assertTrue(probe.audit_batch(self.lines, self.refs, self.streams, report))
        self.assertEqual(report['comparison_summary']['completed_rows'], 24)
        self.assertFalse(report['comparison_summary']['device_certification'])
        for d in report['comparisons'].values():
            self.assertEqual(d['control'], d['candidate'])
            self.assertEqual(d['first']['common_tiles'], 252)
            self.assertTrue(d['warm']['diagnostic_match'])

    def test_late_teardown_rejected_and_relayed(self):
        image = self.root / probe.NATIVE / 'build/hy41_flash'
        strings = subprocess.check_output(['/usr/bin/strings', str(image)], text=True).splitlines()
        faults = [line for line in strings if line.startswith(('[vegajet::kfd] QUARANTINE ',
                                                               '[vegajet::kfd] release refused:'))]
        self.assertEqual(len(faults), 4)
        faults.extend(line for line in strings if 'teardown incomplete:' in line or
                      'uncertain submission' in line or 'driver cleans up' in line)
        self.assertGreaterEqual(len(faults), 7)
        for fault in faults + ['not drained', 'incomplete teardown', 'queue destroy failed',
                               'VJSDMA: GPU 1 SDMA fence timeout after 5000 us',
                               'quarantining the queue']:
            with self.subTest(fault=fault):
                damaged = [*self.lines, fault + '\n']
                with self.assertRaisesRegex(ValueError, 'unsafe native diagnostics'):
                    probe.audit_batch(damaged, self.refs, self.streams, {})
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(ValueError):
                    probe.check_diagnostics(damaged, relay=True)
                self.assertIn(fault, err.getvalue())
        # No trailing newline and a completed PASS do not hide a failure.
        with self.assertRaises(ValueError):
            probe.check_diagnostics(['address check: 450 launches PASS\n', faults[0]])

    def test_one_rank_bit(self):
        altered = [line.replace('at=2633 id=17 r0=419ed4c8:17', 'at=2633 id=17 r0=419ed4c9:17')
                   if line.startswith('HY41V2 ROW') else line for line in self.lines]
        report = {}
        self.assertFalse(probe.audit_batch(altered, self.refs, self.streams, report))
        diff = report['comparisons']['a2633']['first']['first_difference']
        self.assertEqual((diff['position'], diff['rank']), (2633, 0))

    def test_reject_reset_or_lookup_drift(self):
        body = ''.join(self.lines)
        for text in [body.replace('reset=1', 'reset=0'), body.replace('detail=1', 'detail=0'),
                     body.replace('case=a2633', 'case=b3497'), body.replace('count=12', 'count=11'),
                     body.replace('slots=2', 'slots=4'), body.replace('prompt=3497', 'prompt=3498'),
                     body.replace('PRIVATE_STEP i=11 slots=2', 'PRIVATE_STEP i=10 slots=2')]:
            with self.subTest(mutated=len(text)):
                try:
                    ok = probe.audit_batch(text.splitlines(True), self.refs, self.streams, {})
                except ValueError:
                    ok = False
                self.assertFalse(ok)

    def test_archived_arena_and_hsaco(self):
        body = (self.root / 'r2633b/server.log').read_text()
        self.assertEqual(probe.arena(body, 0)['bytes'], list(probe.BASE))
        for text in [body.replace('28554136576', '28554136577'), body.replace('launches PASS', ''),
                     body.replace('477 + 477 + 477', '477 + 477 + 476')]:
            with self.assertRaises(ValueError):
                probe.arena(text, 0)
        with self.assertRaises(ValueError):
            probe.arena(body, probe.EXTRA)
        with self.assertRaises(ValueError):
            probe.hsacos(body, self.kernels, self.root / probe.SUP)
        with self.assertRaises(ValueError):
            probe.hsacos(body.replace('hsaco manifest ok:', 'hsaco skipped:', 1), self.kernels)

    def test_only_one_bounded_native_command(self):
        cmd = probe.command(self.root, self.paths, self.root / 'preview')
        self.assertEqual(cmd.count('--case'), 2)
        self.assertIn('--check-bounds', cmd)
        self.assertEqual(cmd.count('--context'), 1)
        self.assertEqual(cmd[cmd.index('--context')+1], '262144')
        self.assertEqual(cmd[cmd.index('--independent-raw')+1], '2')
        self.assertEqual(cmd[0], str(self.root / probe.NATIVE / 'build/hy41_flash'))
        self.assertEqual(probe.entrypoint('slots2first')[3],str(probe.HERE/'stripe_watch.py'))
        for slug in ('slots2','first','slots4a/b','slots1bad'):
            with self.assertRaises(ValueError):probe.entrypoint(slug)
        self.assertFalse(any(re.search(r'raw[1234]/|--serve|overlay|--arena', token) for token in cmd))
        self.assertEqual(len([s for s in cmd if s.endswith('/hy41_flash')]), 1)

    def test_distinct_historical_and_current_canary(self):
        manifest = json.loads((self.root / 'r2633b/manifest.json').read_text())
        digests = manifest['sha256']
        probe.check_control_sources(digests)
        name, = [k for k in digests if Path(k).name == 'canary.py']
        current = probe.sha(probe.HERE.parent / 'determinism' / 'canary.py')
        self.assertNotEqual(digests[name], current)
        for replacement in [{**digests, name: current}, {**digests, 'canary.py': digests[name]},
                            {k: v for k, v in digests.items() if k != name}]:
            with self.assertRaises(ValueError):
                probe.check_control_sources(replacement)

    def test_sealed_pairs(self):
        ledger = json.loads((self.root / 'slots-control-ledger.json').read_text())
        self.assertEqual(len({ledger[f'r{n}b']['job']['id'] for n in probe.CASES.values()}), 2)
        self.assertTrue(all(ledger[f'r{n}b']['job']['state'] == 'drained' for n in probe.CASES.values()))
        self.assertEqual(len(self.loaded), 197)
        for name, pair in self.refs.items():
            self.assertEqual(probe.boundary_bits(pair[0]), probe.boundary_bits(pair[1]))
            self.assertEqual([x['begin']['reset'] for x in pair], [1, 1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    ARGS = parser.parse_args()
    unittest.main(argv=[sys.argv[0], '-v'])
