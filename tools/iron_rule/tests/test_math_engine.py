#!/usr/bin/env python3
"""Offline integration tests. No stub registry, mock equations or mock proof verdicts."""
from copy import deepcopy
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
from engine import equations as eq, formal_mi50_model as formal, prover, registry, schema

H, M = '3x_mi50_gfx906', 'ds41_giga_fitq_tp3'
OPTS = ['--hw', H, '--model', M]
BUNDLE = registry.load_bundle(H, M)
HW, MODEL, BASE = BUNDLE
EXAMPLES = ROOT/'examples'
FUSION = EXAMPLES/'proved_kd_plus_trunk_mega.json'
TRIM = EXAMPLES/'proved_prefill_grid_trim.json'
RAW = EXAMPLES/'disproved_raw_down_h128.json'


def run(cmd, *args, root=ROOT, stdin=None):
    flags = OPTS if cmd in ('inspect', 'what-if', 'prove') else []
    proc = subprocess.run([sys.executable, '-B', root/'iron-rule', cmd, *flags, *args],
                          capture_output=True, text=True, input=stdin, timeout=10)
    if proc.stderr:
        raise AssertionError(proc.stderr)
    return proc.returncode, json.loads(proc.stdout)


def read(path):
    return schema.strict_loads(path.read_bytes())


def hypothesis():
    row = read(RAW)['kernels'][0]
    row['delta_ms'] = 0
    candidate = read(FUSION)
    del candidate['target_tok_s']
    candidate.update(kernels=[row], expected_step_ms_delta=0, expected_dispatch_delta=0)
    candidate['claims']['min_speedup'] = 1
    return candidate


class CLI(unittest.TestCase):
    def test_wrappers_and_schema(self):
        self.assertEqual((ROOT/'iron-rule').read_bytes(), (ROOT/'vj-math').read_bytes())
        code, data = run('schema')
        self.assertEqual(code, 0)
        self.assertEqual(data, schema.PROPOSAL_SCHEMA)
        self.assertEqual(data['title'], 'VegaJet Optimization Proposal')
        self.assertFalse(data['additionalProperties'])
        self.assertEqual(set(data['properties']['workload']['enum']), set(BASE['workloads']))

    def test_list_verified(self):
        rc, data = run('list')
        self.assertEqual(rc, 0)
        self.assertTrue(data['lock_verified'])
        self.assertEqual(data['hardware'], [H])
        self.assertEqual(data['models'], [M, 'ds41_iq1m_tp3', 'nemochonk_nano_tp3',
                                          'qwen4_35b_a3b_udq4kxl_replica', 'qwen4_35b_a3b_udq4kxl_tp3'])
        self.assertEqual(data['baselines'], ['qwen4_one_card_build2', 'w33_anchors'])

    def test_inspect(self):
        rc, data = run('inspect')
        self.assertEqual(rc, 0)
        self.assertTrue(data['lock_verified'])
        self.assertEqual(len(data['workloads']['raw_m1']['top_bottlenecks']), 2)
        self.assertEqual(data['workloads']['repeat128']['coverage'], 'partial')
        self.assertIn('vj_ds41_fitq_t3_gu_m', BASE['workloads']['repeat128']['kernels'])
        self.assertIn('vj_ds41_verify_wob_ar_v6_m12', BASE['workloads']['repeat128']['kernels'])
        for name in ('raw_m1', 'prefill256', 'prefill1200'):
            rc, one = run('inspect', '--workload', name)
            self.assertEqual(rc, 0)
            self.assertEqual(one['workloads'], {name: data['workloads'][name]})

    def test_what_if(self):
        for name, acc in [('repeat128', 11.6), ('prose64', 2.4), ('code64', 4.8)]:
            rc, data = run('what-if', '--workload', name)
            self.assertEqual(rc, 0)
            self.assertEqual(data['baseline']['accepted'], acc)
            self.assertEqual(data['baseline']['measured_tok_s'], BASE['workloads'][name]['tok_s'])
            self.assertAlmostEqual(data['baseline']['tok_s'], acc*1000/BASE['workloads'][name]['step_ms'])
        rc, data = run('what-if', '--workload', 'repeat128', '--delta-ms', '-6.5', '--accepted', '4.8',
                       '--target-tok-s', '100')
        self.assertEqual(rc, 0)
        self.assertTrue(data['target']['hit_by_scenario'])
        self.assertAlmostEqual(data['scenario']['new_step_ms'], 33.245)
        self.assertAlmostEqual(data['scenario']['speedup'], .4947, places=4)
        rc, data = run('what-if', '--workload', 'repeat128', '--target-tok-s', '9999')
        self.assertFalse(data['target']['amdahl_possible_at_accepted'])
        rc, data = run('what-if', '--workload', 'prefill3200', '--delta-ms', '-18')
        self.assertEqual(rc, 2)
        self.assertIsNone(data['scenario']['tok_s'])

    def test_real_examples_and_stdin(self):
        paths = sorted(EXAMPLES.glob('*.json'))
        self.assertEqual(len(paths), 4)
        for path in paths:
            p = schema.normalize_proposal(read(path))
            rc, data = run('prove', '--proposal', path)
            positive = path.name.startswith('proved_')
            self.assertEqual(rc, 0 if positive else 2, data)
            self.assertEqual(data['verdict'], 'PROVED' if positive else 'DISPROVED')
            self.assertTrue(data['lock_verified'])
            self.assertEqual(data['proof'], prover.prove_proposal(*BUNDLE, p))
            metrics = data['proof']['metrics']
            if positive:
                self.assertGreater(metrics['gain_pct'], 0)
                self.assertGreaterEqual(metrics['speedup_x'], p['claims']['min_speedup'])
                self.assertLessEqual(metrics['proposed_tok_s'], metrics['amdahl_max_tok_s'])
            if path == RAW:
                self.assertAlmostEqual(metrics['amdahl_max_tok_s'], 77.274, places=3)
        self.assertEqual(run('prove', '--proposal', '-', stdin=FUSION.read_text()), run('prove', '--proposal', FUSION))

    def test_usage_input_error(self):
        rc, data = run('prove', '--proposal', ROOT/'missing.json')
        self.assertEqual((rc, data['status']), (1, 'INPUT_ERROR'))

    def test_legacy_is_not_a_proof(self):
        def diag(v, s, d, g, t):
            return run('verify-code', '--proposal', FUSION, '--actual-vgpr', v, '--actual-spills', s,
                       '--actual-dispatches', d, '--actual-grid', g, '--actual-text-bytes', t)
        rc, data = diag('40', '0', '40', '4608', '16000')
        self.assertEqual((rc, data['verdict']), (0, 'DIAGNOSTIC_ONLY'))
        self.assertFalse(data['promotion_authorized'])
        rc, data = diag('97', '0', '19', '479', '19120')
        self.assertEqual((rc, data['verdict']), (2, 'DISPROVED'))
        self.assertGreaterEqual(len(data['violations']), 4)

    def test_reject_ambiguous_json(self):
        raw = FUSION.read_text()
        for text in ('{}', '[]', raw.replace('"vgpr": 40', '"vgpr": 1, "vgpr": 40'),
                     *(raw.replace('"vgpr": 40', '"vgpr": '+s) for s in ('NaN','Infinity','1e400','true','"40"'))):
            rc, data = run('prove', '--proposal', '-', stdin=text)
            self.assertEqual((rc, data['verdict']), (2, 'DISPROVED'))

    def test_wrong_role(self):
        for cmd in ('inspect', 'prove'):
            args = ['--proposal', FUSION] if cmd == 'prove' else []
            rc, data = run(cmd, '--model', '../hw/'+H, *args)
            self.assertEqual((rc, data['status']), (3, 'TAMPERED_SPEC'))


class Proof(unittest.TestCase):
    def reject(self, p, expected=None):
        result = prover.prove_proposal(*BUNDLE, p)
        self.assertEqual(result['verdict'], 'DISPROVED', p)
        self.assertTrue(result['disproof_reasons'])
        if expected:
            self.assertIn(expected, [c['name'] for c in result['proof_checks'] if not c['passed']], result)

    def test_schema(self):
        for delta in ({'kernel_spec': {}}, {'target_baseline_ms': 39}, {'dispatch_delta': 0},
                      {'claims': {'max_barier': 1}}, {'kernels': []}, {'expected_accepted': float('nan')}):
            self.reject({**read(FUSION), **delta}, 'schema')
        for key in ('sgpr_spill_count', 'grid', 'lds_bytes', 'private_segment_fixed_size', 'abi'):
            p = read(FUSION)
            del p['kernels'][0][key]
            self.reject(p, 'schema')

    def test_every_kernel(self):
        p = read(FUSION)
        p['kernels'].append(hypothesis()['kernels'][0])
        self.assertEqual(prover.prove_proposal(*BUNDLE, p)['verdict'], 'PROVED')
        for change in (dict(vgpr=256), dict(sgpr=107), dict(lds_bytes=70000), dict(dynamic_lds_bytes=65536),
                       dict(vgpr_spill_count=1), dict(sgpr_spill_count=1), dict(private_segment_fixed_size=1),
                       dict(text_bytes=65537), dict(uses_dynamic_stack=True), dict(block_size=2048),
                       dict(grid=2**32), dict(dispatches=3000), dict(active_wgs=1), dict(active_wgs=257),
                       dict(name='unknown'), dict(hbm_bytes=0), dict(ops_dp4a=0), dict(bar0_bytes=24000000000),
                       dict(abi={'kernarg_bytes':1,'hidden_block_count_x_offset':12})):
            with self.subTest(change=change):
                q = deepcopy(p)
                q['kernels'][1].update(change)
                self.reject(q)
        p['kernels'].append(deepcopy(p['kernels'][0]))
        self.reject(p, 'schema')

    def test_no_timing_or_roi_bypass(self):
        for dt in (-100, -3.296, -2, -.19, -.001, 0):
            p = read(FUSION)
            p['kernels'][0]['delta_ms'] = p['expected_step_ms_delta'] = dt
            self.reject(p, 'modeled_delta')
        for top in (dict(expected_dispatch_delta=120), dict(expected_accepted=20), dict(scope='token'),
                    dict(target_tok_s=1e6), dict(expected_step_ms_delta=-100), dict(workload='repeat128'),
                    dict(claims={'min_speedup':5,'max_dispatch_delta':0})):
            self.reject({**read(FUSION), **top})
        p = read(TRIM)
        p['kernels'][0]['bar0_bytes'] = 24_000_000_000
        self.reject(p, 'step_floor')
        p = read(FUSION)
        p['expected_dispatch_delta'] = p['claims']['max_dispatch_delta'] = 2000
        self.reject(p, 'queue_bound')
        for field in ('bar0_bytes','hbm_bytes','ops_dp4a','flops_fp16','flops_fp32'):
            p = read(FUSION)
            p['kernels'][0][field] = 10**15
            self.reject(p, 'physical_floor')
        p = read(TRIM)
        p['workload'] = 'prefill3200'
        self.reject(p, 'measured_target')

    def test_no_modeled_regression_even_with_low_claim(self):
        # Counterfactual fixture: preserve all timing evidence, drop acceptance by half.
        baseline = read(ROOT/'specs/baselines/w33_anchors.json')
        p = read(FUSION)
        baseline['workloads'][p['workload']]['accepted_tokens'] = 2
        p['target_tok_s'] = 1
        p['claims']['min_speedup'] = 1
        proof = prover.prove_proposal(HW, MODEL, baseline, p)
        self.assertLess(proof['metrics']['gain_pct'], 0)
        self.assertEqual(proof['verdict'], 'DISPROVED')
        self.assertIn('net_speedup_bound', [c['name'] for c in proof['proof_checks'] if not c['passed']])

    def test_nonpromoting_hypothesis(self):
        p = hypothesis()
        rc, data = run('prove', '--proposal', '-', stdin=json.dumps(p))
        self.assertEqual((rc, data['ok'], data['verdict']), (2, False, 'HYPOTHESIS'))
        p['claims']['min_speedup'] = 1.01
        self.reject(p, 'net_speedup_bound')

    def test_negative_step_never_clamps(self):
        for bad in ({'X': -1}, {'vj_ds41_fitq_raw_down_h128': -100},
                    [{'name':'X','baseline_ms':10,'delta_ms':-1}]):
            with self.assertRaises(ValueError):
                eq.calc_step_and_tok_s(*BUNDLE, 'raw_m1', bad)

    def test_vram(self):
        def budget(m, extra=0):
            return eq.calc_vram_admission(HW, MODEL, m, 792320, extra)
        self.assertTrue(budget(128)['fits'])
        self.assertFalse(budget(256)['fits'])
        self.assertEqual(budget(256)['margins'], [-250163536,80225520,-249638992])
        limit = budget(128)['headroom_bytes']
        self.assertTrue(budget(128,limit)['fits'])
        self.assertFalse(budget(128,limit+1)['fits'])
        for delta in ({'extra_vram_bytes':1500000000}, {'M':256}, {'M':1}, {'row_bytes':1}):
            self.reject({**read(FUSION), **delta})
        with self.assertRaises(KeyError):
            eq.calc_vram_admission(HW, {}, 128, 792320)

    def test_physics_and_perturbation(self):
        k = dict(empty_wgs=6800000, bar0_bytes=24000000, bar0_syncs=1)
        time = eq.calc_kernel_time_us(HW, k)
        self.assertEqual((time['t_empty_wg_us'], time['t_bar0_us'], time['t_launch_us']), (23800,1012,4.5))
        self.assertEqual(formal.bar0_ms(24000000,1), 1.012)
        self.assertEqual(formal.empty_wg_ms(6800000), 23.8)
        self.assertEqual(formal.launch_ms(1), .0045)
        occ = eq.calc_occupancy(HW, 40, 32, 21505, 384)
        self.assertEqual((occ['lds_alloc_bytes'],occ['active_waves_per_cu'],occ['hbm_efficiency']), (22016,12,.78))
        self.assertEqual(eq.calc_occupancy(HW, 45, 80, 0, 192)['active_waves_per_cu'], 18)
        hw = read(ROOT/'specs/hw'/f'{H}.json')
        hw['pcie_bar0']['unidirectional_gbs'] /= 2
        self.assertEqual(eq.calc_kernel_time_us(hw,k)['t_bar0_us'], 2012)
        del hw['launch_overhead']
        with self.assertRaises(KeyError):
            eq.calc_kernel_time_us(hw,k)


class Integrity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.mirror = Path(temp.name)
        self.specs = self.mirror/'specs'
        shutil.copytree(ROOT/'specs', self.specs)
        for name in ('cli','engine'):
            shutil.copytree(ROOT/name, self.mirror/name, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copyfile(ROOT/'vj-math', self.mirror/'iron-rule')
        self.hw = self.specs/'hw'/f'{H}.json'

    def test_tamper_all_commands(self):
        self.hw.write_bytes(self.hw.read_bytes()+b' ')
        for cmd in ('list','inspect','prove'):
            args = ['--proposal',FUSION] if cmd == 'prove' else []
            rc, data = run(cmd, *args, root=self.mirror)
            self.assertEqual((rc,data['status']), (3,'TAMPERED_SPEC'))
        check = subprocess.run([sys.executable,'-B',ROOT/'tools/seal_specs.py','--verify','--specs-dir',self.specs],
                               capture_output=True)
        self.assertEqual(check.returncode, 1)

    def test_postcheck_swap_and_freeze(self):
        orig = registry.verify_spec_hash
        calls = []
        def flip(path,*args):
            digest = orig(path,*args)
            if path == self.hw:
                calls.append(path)
                path.write_text(json.dumps(dict(read(path), arch='changed_after_check')))
            return digest
        with patch.object(registry, 'verify_spec_hash', flip):
            bundle = registry.load_bundle(H, M, specs_dir=self.specs)
        self.assertEqual(calls, [self.hw])
        self.assertEqual(bundle.hw['arch'], 'gfx906')
        self.assertEqual(bundle.verified_hashes, BUNDLE.verified_hashes)
        with self.assertRaises(TypeError):
            bundle.hw['gpus'][0]['rank'] = 9
        with self.assertRaises(registry.TamperedSpecError):
            registry.load_bundle(H, M, specs_dir=self.specs)

    def test_rehashed_unreviewed_spec_and_lock(self):
        # Even a consistent replacement spec + lock must not redefine trust.
        lock = self.specs/'LOCKFILE.json'
        changed = read(lock)
        doc = read(self.hw)
        doc['pcie_bar0']['unidirectional_gbs'] = 9999
        self.hw.write_text(json.dumps(doc))
        changed['files']['hw/'+self.hw.name] = registry.metadata(self.hw.read_bytes(),doc)
        lock.write_text(json.dumps(changed))
        self.assertEqual(run('list',root=self.mirror)[0], 3)
        # Even whitespace on the lock alone changes the reviewed digest.
        self.hw.write_bytes((ROOT/'specs/hw'/self.hw.name).read_bytes())
        lock.write_bytes((ROOT/'specs/LOCKFILE.json').read_bytes()+b' ')
        self.assertEqual(run('list',root=self.mirror)[0], 3)

    def test_role_symlink_inventory_and_metadata(self):
        def rejected():
            with self.assertRaises(registry.TamperedSpecError):
                registry.load_bundle(H, M, specs_dir=self.specs)
        lock = self.specs/'LOCKFILE.json'
        original = lock.read_bytes()
        for field in ('bytes','sha256_raw','sha256_canonical'):
            modified = json.loads(original)
            modified['files']['hw/'+self.hw.name][field] = 0 if field == 'bytes' else '0'*64
            lock.write_text(json.dumps(modified))
            rejected()
        lock.write_bytes(original.replace(b'"files":',b'"files":{},"files":'))
        rejected()
        lock.write_bytes(original)
        extra = self.specs/'baselines/stray.json'
        extra.write_text('{}')
        rejected()
        extra.unlink()
        self.hw.unlink()
        self.hw.symlink_to(ROOT/'specs/hw'/self.hw.name)
        rejected()
        self.hw.unlink()
        for change in ({'spec_type':'model'}, {'schema_version':0}, {'spec_id':'wrong'}):
            doc = {**read(ROOT/'specs/hw'/self.hw.name), **change}
            self.hw.write_text(json.dumps(doc))
            modified = json.loads(original)
            modified['files']['hw/'+self.hw.name] = registry.metadata(self.hw.read_bytes(),doc)
            lock.write_text(json.dumps(modified))
            rejected()


if __name__ == '__main__':
    unittest.main()
