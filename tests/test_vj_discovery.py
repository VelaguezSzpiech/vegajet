import os
import csv
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import vj_opt_store as store


class DiscoveryTests(unittest.TestCase):
    def test_invalidate_migrates_and_regenerates_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            state, kb = Path(tmp) / 'state', Path(tmp) / 'kb'
            state.mkdir()
            with closing(sqlite3.connect(state / 'vj_opt.db')) as db, db:
                db.execute(store.SCHEMA)
                db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           ('old', '2020', 'a', 'b', 'w', 'm', 'task', 1, 2., None, None, None, 1, 'PASS', ''))
            result = subprocess.run([sys.executable, str(ROOT / 'tools/vj_opt_store.py'), '--state-dir', str(state),
                                     '--kb-dir', str(kb), '--invalidate', 'old'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with closing(sqlite3.connect(state / 'vj_opt.db')) as db:
                self.assertEqual(db.execute('SELECT valid FROM runs WHERE run_id="old"').fetchone(), (0,))
            self.assertFalse(store.history(state, 'task'))
            with (kb / 'EXPERIMENT_LEDGER.tsv').open() as f:
                self.assertEqual(list(csv.DictReader(f, delimiter='\t')), [])

    def test_orchestrator_measured_fractions_and_prerequisites(self):
        from vj_orchestrate import select_next
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            common = {'objective':'Improve','metric':'ms','ceiling':2,'allowed_files':['core/vm_split_policy.cpp'],'tier':1}
            for id_, requires in [('task00', []), ('task01', ['task00'])]:
                (path / (id_ + '.json')).write_text(json.dumps(dict(common, id=id_, requires=requires, stall_tags=['HBM_BOUND'])))
            report = {'summary':{'wall_step_ms':10}, 'findings':[{'tag':'HBM_BOUND','evidence_ms':4}]}
            selected = select_next(path, ROOT, report, set(), 2)
            self.assertEqual(selected['task_id'], 'task00')
            self.assertAlmostEqual(selected['fraction'], .4)
            self.assertAlmostEqual(selected['speedup'], 1.25)
            self.assertEqual(select_next(path, ROOT, report, {'task00'}, 2)['task_id'], 'task01')

    def test_orchestrator_cli_reads_brief_and_skips_valid_plateau(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            specs, state, kb = base / 'specs', base / 'state', base / 'kb'
            specs.mkdir()
            brief = base / 'xray_brief.md'
            brief.write_text('# VegaJet X-Ray v4\nWall 10.0 ms; GPU 8.0 ms; throughput N/A tok/s\n'
                             '## Ranked evidence\n- HBM_BOUND moe rank 2: 4.0 ms; measured; target N/A\n'
                             '- AQL_GAP outside span: 2.0 ms; measured; target N/A\n')
            common = {'objective': 'Improve', 'metric': 'ms', 'ceiling': 2,
                      'allowed_files': ['core/vm_split_policy.cpp'], 'tier': 1}
            for name, tag in [('top', 'HBM_BOUND'), ('next', 'AQL_GAP')]:
                (specs / (name + '.json')).write_text(json.dumps(dict(common, id=name, stall_tags=[tag])))
            command = [sys.executable, str(ROOT / 'tools/vj_orchestrate.py'), '--spec-dir', str(specs),
                       '--state-dir', str(state), '--xray', str(brief)]

            def pick():
                return json.loads(subprocess.check_output(command, text=True))

            self.assertEqual(pick()['task_id'], 'top')
            failed = [store.record(state, kb, base / 'seed', status=3, parent_sha='a', candidate_sha='b',
                                   worker_id='w', model_id='m', task_id='top', tier=1, failure_reason='no gain')
                      for _ in range(5)]
            selected = pick()
            self.assertEqual(selected['task_id'], 'next')
            self.assertAlmostEqual(selected['fraction'], .2)
            subprocess.run([sys.executable, str(ROOT / 'tools/vj_opt_store.py'), '--state-dir', str(state),
                            '--kb-dir', str(kb), '--invalidate', failed[-1]], check=True)
            self.assertEqual(pick()['task_id'], 'top')

    def test_evidence_pack_roundtrip(self):
        from vj_pack_task import load_task, task_markdown, judge_command
        from vj_opt_store import retrieve
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            state = base / 'state'
            run = store.record(state, base / 'kb', base / 'seed', status=0, parent_sha='a', candidate_sha='b',
                               worker_id='w', model_id='m', task_id='task', tier=1, metric_ms=8., parity_ok=1,
                               failure_reason='')
            cmd = [sys.executable, str(ROOT / 'tools/vj_opt_store.py'), '--state-dir', str(state), '--evidence', run,
                   '--tag', 'HBM_BOUND', '--baseline-ms', '10', '--architecture', 'gfx906', '--pattern', 'Measured coalescing']
            self.assertEqual(subprocess.run(cmd).returncode, 0)
            self.assertEqual(retrieve(state, ['HBM_BOUND'])[0]['run_id'], run)
            spec = base / 'task.json'
            spec.write_text(json.dumps({'id':'task','objective':'Reduce latency','metric':'ms','ceiling':5,
                'allowed_files':['core/vm_split_policy.cpp'], 'tier':3, 'layout':['first'], 'stop':['stop now'],
                'stall_tags':['HBM_BOUND'], 'requires':['task00'], 'judge':{'model_env':'VJ_HY4_MODEL'}}))
            self.enterContext(patch.dict(os.environ))  # Tier 3 gates export the model var; load_task reads it
            os.environ.pop('VJ_HY4_MODEL', None)
            task = load_task(spec, ROOT)
            card = task_markdown(task, state, base / 'seed')
            self.assertIn('Measured coalescing', card)
            self.assertIn('first', card)
            self.assertIn('stop now', card)
            self.assertIn('"$VJ_HY4_MODEL"', card)
            with self.assertRaises(ValueError):
                judge_command(task)
            self.assertTrue(2048 <= len(card.encode()) <= 4096)
            result = subprocess.run([sys.executable, str(ROOT / 'tools/vj_opt_store.py'), '--state-dir', str(state),
                                     '--kb-dir', str(base / 'kb'), '--invalidate', run])
            self.assertEqual(result.returncode, 0)
            self.assertEqual(retrieve(state, ['HBM_BOUND']), [])
            self.assertNotIn('Measured coalescing', task_markdown(task, state, base / 'seed'))

    def test_allowlist_admits_a_helper_and_two_call_sites_but_no_more(self):
        from vj_pack_task import allowed_paths
        three = ['core/quant_repacker.hpp', 'core/vm_engine.cpp', 'core/vm_weight_upload.cpp']
        self.assertEqual(allowed_paths(three), tuple(three))
        for bad in ([], three + ['core/vm_split_policy.cpp'], ['core/a.cpp', 'core/a.cpp'], ['tests/x.cpp']):
            with self.assertRaises(ValueError):
                allowed_paths(bad)

    def test_completed_attestation_persists_and_needs_no_xray(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            specs, state = base / 'specs', base / 'state'
            specs.mkdir()
            common = {'objective': 'Improve', 'metric': 'ms', 'ceiling': 2,
                      'allowed_files': ['core/vm_split_policy.cpp'], 'tier': 2}
            (specs / 'a.json').write_text(json.dumps(dict(common, id='a')))
            (specs / 'b.json').write_text(json.dumps(dict(common, id='b', requires=['a'])))
            command = [sys.executable, str(ROOT / 'tools/vj_orchestrate.py'), '--spec-dir', str(specs),
                       '--state-dir', str(state)]
            self.assertEqual(json.loads(subprocess.check_output(command, text=True))['task_id'], 'a')
            out = subprocess.check_output([*command, '--completed', 'a'], text=True)
            self.assertIn('attested a at ', out)
            self.assertEqual(store.completed(state), {'a'})
            # The attestation is durable: a later call without --completed skips 'a' and unlocks 'b'.
            self.assertEqual(json.loads(subprocess.check_output(command, text=True))['task_id'], 'b')
            bad = subprocess.run([*command, '--completed', 'nope'], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 4)
            self.assertIn('unknown task id', bad.stderr)


if __name__ == '__main__':
    unittest.main()
