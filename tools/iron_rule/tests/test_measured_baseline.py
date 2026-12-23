import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import compose, equations, prover, registry
from engine.schema import normalize_proposal, validate_baseline

H, M = '3x_mi50_gfx906', 'qwen4_35b_a3b_udq4kxl_tp3'  # no three-card run exists
ONE = 'qwen4_35b_a3b_udq4kxl_replica'
W = 'decode_c1_mtp0_x1_n96_p32'
# Made-up numbers in the exact output format of vj_q4_engine.
RUN = '''== chats 8, mtp 0, n 64, copies 2
prefill 1000 tokens in 500.0 ms = 2000.0 tok/s
decode 504 tokens in {ms} ms = 1.0 tok/s, 126 steps, 1.00 ms per step, output 00000000000000aa
'''
LOG = RUN.format(ms='1260.0') + RUN.format(ms='1270.0') + RUN.format(ms='1250.0') + '''== chats 1, mtp 2, n 24, copies 1
chat 0: 1 2 3
prefill 10 tokens in 20.0 ms = 500.0 tok/s
decode 23 tokens in 100.0 ms = 230.0 tok/s, 10 steps, 10.00 ms per step, output 00000000000000bb
drafts 20, accepted 13
== chats 1, mtp 0, n 32, copies 1, profiled (slower)
       12.0 us  router x40
prefill 10 tokens in 90.0 ms = 111.1 tok/s
decode 31 tokens in 900.0 ms = 34.4 tok/s, 31 steps, 29.03 ms per step, output 00000000000000cc
peak junction 60 C, paused 0.0 ms
'''


def cli(*args):
    p = subprocess.run([sys.executable, '-B', str(ROOT/'cli/vj_math_cli.py'), *args], capture_output=True, text=True)
    return p.returncode, json.loads(p.stdout)


class MissingBaseline(unittest.TestCase):
    def test_reported_as_missing_not_tampered(self):
        proposal = str(ROOT/'does_not_matter.json')
        for cmd in (['inspect'], ['what-if', '--workload', 'raw_m1'], ['prove', '--proposal', proposal]):
            for model in (M, 'nemochonk_nano_tp3'):
                rc, out = cli(cmd[0], '--hw', H, '--model', model, *cmd[1:])
                self.assertEqual((rc, out['ok'], out['status']), (2, False, 'NO_MEASURED_BASELINE'))
                self.assertEqual(out['needed']['format']['format'], 'measured_v1')
        self.assertEqual(cli('compose', '--model', M, proposal)[1]['status'], 'NO_MEASURED_BASELINE')

    def test_other_refusals_stay(self):
        with self.assertRaises(registry.TamperedSpecError):
            registry.load_bundle(H, M, 'w33_anchors')
        self.assertEqual(cli('inspect', '--hw', H, '--model', 'unknown')[1]['status'], 'INPUT_ERROR')
        self.assertEqual(cli('inspect', '--hw', H, '--model', 'ds41_giga_fitq_tp3', '--workload', 'nope')[0], 1)


class MeasuredBaseline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name, text in (('run.log', LOG), ('engine', 'e'), ('q4.hsaco', 'k'), ('SHA256SUMS', 'a'*64 + '  w.g' 'guf\n')):
            (self.dir/name).write_text(text)
        self.out = self.dir/'qwen4_first.json'

    def build(self):
        return subprocess.run([sys.executable, '-B', str(ROOT/'tools/build_baseline.py'), '--log', str(self.dir/'run.log'),
                               '--command', 'x', '--engine', str(self.dir/'engine'), '--kernels', str(self.dir),
                               '--weights-sums', str(self.dir/'SHA256SUMS'), '--model', M, '--out', str(self.out)],
                              capture_output=True, text=True)

    def test_log_to_sealed_inspect(self):
        self.assertEqual(self.build().returncode, 0)
        base = json.loads(self.out.read_text())
        self.assertEqual(len(base['workloads']), 4)  # the profiled run is left out
        specs = self.dir/'specs'
        shutil.copytree(ROOT/'specs', specs)
        shutil.copy(self.out, specs/'baselines')
        _, entries = registry.snapshot(specs, sealing=True)
        (specs/'LOCKFILE.json').write_text(json.dumps(dict(schema_version=1, files=entries, file_count=len(entries))))
        with self.assertRaises(registry.TamperedSpecError):  # a new lock needs a reviewed anchor
            registry.load_bundle(H, M, specs_dir=specs)
        with patch.object(registry, 'LOCK_SHA256', registry.sha256_file(specs/'LOCKFILE.json')):
            bundle = registry.load_bundle(H, M, specs_dir=specs)
            self.assertEqual(registry.load_bundle(H, 'ds41_giga_fitq_tp3', specs_dir=specs).baseline['spec_id'], 'w33_anchors')
        name = 'decode_c8_mtp0_x2_n64_p1000'
        wl, perf = bundle.baseline['workloads'][name], equations.calc_step_and_tok_s(*bundle, name)
        self.assertEqual((wl['repeats'], wl['wall_ms'], wl['step_ms'], wl['accepted_tokens'], wl['tok_s']), (3, 1260., 20., 4., 400.))
        self.assertEqual(perf['baseline_tok_s']*wl['copies'], wl['tok_s'])
        self.assertEqual(bundle.baseline['workloads']['decode_c1_mtp2_x1_n24_p10']['accepted'], 13)

    def test_bad_files_are_refused(self):
        self.build()
        good = json.loads(self.out.read_text())
        validate_baseline(good)
        name = 'decode_c8_mtp0_x2_n64_p1000'
        for change in (lambda b: b['workloads'][name].update(step_ms=19.95), lambda b: b['workloads'][name].update(tok_s=500.),
                       lambda b: b['workloads'][name].update(steps=0), lambda b: b['workloads'][name].update(extra=1),
                       lambda b: b['workloads'][name].update(kernels={'k': dict(calls=1, stages=1, total_ms=21., mri_stamped=True)}),
                       lambda b: b['evidence'].update(log_sha256=''), lambda b: b.update(workloads={}),
                       lambda b: b.update(model_id='ds41_giga_fitq_tp3'), lambda b: b.update(format='other')):
            bad = copy.deepcopy(good)
            change(bad)
            with self.assertRaises(ValueError):
                validate_baseline(bad)
        # DS41 cannot escape its own checks by carrying the new label.
        with self.assertRaises(ValueError):
            validate_baseline(dict(json.loads((ROOT/'specs/baselines/w33_anchors.json').read_text()), format='measured_v1'))

    def test_changed_output_between_repeats_is_refused(self):
        (self.dir/'run.log').write_text(LOG.replace('00000000000000aa', '00000000000000ab', 1))
        self.assertNotEqual(self.build().returncode, 0)


class OneCardBaseline(unittest.TestCase):
    """The sealed first run of the claude lane: single runs, launch counts and stage times."""
    @classmethod
    def setUpClass(cls):
        cls.bundle = registry.load_bundle(H, ONE)
        cls.wl = cls.bundle.baseline['workloads'][W]

    def proposal(self, name='vj_q4_site_hc_down_m1', delta=None, workload=W, **row):
        b = self.wl['kernels'][name]
        plan = b.get('plan') or dict(dispatches=b['calls'], grid=384, active_wgs=384, block_size=256, min_hbm_bytes=0, min_ops_dp4a=0,
                                     abi=dict(kernarg_bytes=72, hidden_block_count_x_offset=None))
        dd = plan['dispatches'] - b['calls']
        delta = (equations.launch_us(self.bundle.hw, plan['dispatches']) - equations.launch_us(self.bundle.hw, b['calls']))/1000 if delta is None else delta
        k = dict(name=name, abi=dict(plan['abi']), vgpr=40, sgpr=52, lds_bytes=512, dynamic_lds_bytes=0, text_bytes=4096, vgpr_spill_count=0,
                 sgpr_spill_count=0, private_segment_fixed_size=0, uses_dynamic_stack=False, dispatches=plan['dispatches'], block_size=256,
                 grid=plan['grid'], active_wgs=plan['active_wgs'], hbm_bytes=plan['min_hbm_bytes'], ops_dp4a=plan['min_ops_dp4a'],
                 flops_fp16=0, flops_fp32=0, bar0_bytes=0, bar0_syncs=0, delta_ms=delta)
        k.update(row)
        return dict(schema_version='2.0', id=name, title='t', workload=workload, scope='step', expected_step_ms_delta=delta, expected_accepted=1.0,
                    expected_dispatch_delta=dd, claims=dict(min_speedup=1.0, max_dispatch_delta=max(dd, 0)), kernels=[k])

    def failed(self, p):
        proof = prover.prove_proposal(*self.bundle, p)
        return proof['verdict'], [c['name'] for c in proof['proof_checks'] if not c['passed']]

    def test_single_runs_and_counts(self):
        self.assertEqual({w['repeats'] for w in self.bundle.baseline['workloads'].values()}, {1})
        measured = [k for k in self.wl['kernels'].values() if 'derived' not in k]
        self.assertEqual(sum(k['calls'] for k in measured) + 1, self.wl['launches'])  # the n-gram stage is mixed with prefill
        self.assertLess(sum(k['total_ms'] for k in measured), self.wl['step_ms'])

    def test_workload_names_belong_to_the_model(self):
        self.assertEqual(self.failed(self.proposal()), ('PROVED', []))
        self.assertEqual(self.failed(self.proposal(workload='raw_m1'))[0], 'DISPROVED')
        with self.assertRaises(ValueError):
            normalize_proposal(self.proposal())  # DS41 names without a model
        ds41 = registry.load_bundle(H, 'ds41_giga_fitq_tp3')
        self.assertEqual(prover.prove_proposal(*ds41, self.proposal())['verdict'], 'DISPROVED')

    def test_checks_still_bite(self):
        self.assertIn('modeled_delta', self.failed(self.proposal(delta=-1.5))[1])
        self.assertIn('plan', self.failed(self.proposal('q4_gemv_m1/2', delta=-0.5))[1])
        self.assertIn('occupancy_bound', self.failed(self.proposal(vgpr=200))[1])
        self.assertIn('amdahl_roi', self.failed(self.proposal('q4_route'))[1])
        self.assertIn('vram_bound', self.failed(dict(self.proposal(), extra_vram_bytes=5*10**9))[1])
        self.assertIn('resident_plan', self.failed(dict(self.proposal(), M=16))[1])

    def test_same_stage_cannot_be_saved_twice(self):
        names = lambda *p: {c['type'] for c in compose.compose_proposals(*self.bundle, p)['conflicts']}
        self.assertIn('source_overlap', names(self.proposal(), self.proposal('q4_hc_down_m1/65', delta=-0.1)))
        self.assertEqual(names(self.proposal(), self.proposal('q4_route')), set())
        base = json.loads((ROOT/'specs/baselines/qwen4_one_card_build2.json').read_text())
        base['workloads'][W]['merged']['q4_route']['source_calls']['q4_norm/4'] = 3  # 79 + 3 of 81
        with self.assertRaises(ValueError):
            validate_baseline(base)


if __name__ == '__main__':
    unittest.main()
