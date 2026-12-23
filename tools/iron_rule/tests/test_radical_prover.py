#!/usr/bin/env python3
"""Offline tests for the Radical Iron Rule extensions (fusion, async BAR0, phrase MTP, compose)."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import compose, equations as eq, prover, radical, registry, schema

H, M = '3x_mi50_gfx906', 'ds41_giga_fitq_tp3'
BUNDLE = registry.load_bundle(H, M)
HW, MODEL, BASE = BUNDLE
RAD = ROOT / 'radical_examples'
FUSION = RAD / 'fusion_gu_m12_act_repeat128.json'
ASYNC = RAD / 'async_bar0_wob_ar_repeat128.json'
PHRASE = RAD / 'phrase_mtp_prose64_M4.json'
TAG = ROOT / 'examples' / 'proved_kd_plus_trunk_mega.json'
RAW = ROOT / 'examples' / 'disproved_raw_down_h128.json'


def read(path):
    return schema.strict_loads(path.read_bytes())


def run_cli(cmd, *args, stdin=None):
    proc = subprocess.run([sys.executable, '-B', ROOT / 'iron-rule', cmd, *args],
                          capture_output=True, text=True, input=stdin, timeout=20)
    if proc.stderr:
        raise AssertionError(proc.stderr)
    return proc.returncode, json.loads(proc.stdout)


def prove(p):
    return prover.prove_proposal(*BUNDLE, p)


class RadicalSchema(unittest.TestCase):
    def test_schema_declares_radical_fields_backwards_compatibly(self):
        rc, data = run_cli('schema')
        self.assertEqual(rc, 0)
        self.assertEqual(data, schema.PROPOSAL_SCHEMA)
        props = data['properties']
        for field in ('kind', 'fusion_chain', 'async_bar0_overlap', 'phrase_mtp', 'flags', 'conflicts_with'):
            self.assertIn(field, props)
        self.assertEqual(set(props['kind']['enum']),
                         {'kernel_delta', 'fusion_chain', 'async_bar0_overlap', 'phrase_mtp'})
        # Legacy v2 proposal still validates and still proves.
        p = read(TAG)
        self.assertEqual(p.get('kind', 'kernel_delta'), 'kernel_delta')
        self.assertEqual(schema.normalize_proposal(p), p)

    def test_kind_block_mismatch_rejected_by_schema(self):
        cases = []
        q = read(TAG); q['kind'] = 'fusion_chain'; cases.append(q)
        q = read(TAG); q['fusion_chain'] = read(FUSION)['fusion_chain']; cases.append(q)
        q = read(FUSION); q['kind'] = 'async_bar0_overlap'; cases.append(q)
        q = read(FUSION); q['kind'] = 'phrase_mtp'; cases.append(q)
        for q in cases:
            res = prove(q)
            self.assertEqual(res['verdict'], 'DISPROVED', q.get('id'))
            self.assertEqual(res['proof_checks'][0]['name'], 'schema')


class FusionChainProof(unittest.TestCase):
    def test_fusion_example_proved_with_exact_derivations(self):
        rc, data = run_cli('prove', '--hw', H, '--model', M, '--proposal', str(FUSION))
        self.assertEqual((rc, data['verdict']), (0, 'PROVED'), data)
        proof = data['proof']
        metrics = proof['metrics']
        self.assertAlmostEqual(metrics['eliminated_hbm_bytes'], 9830400)
        self.assertEqual(metrics['eliminated_launches'], 40)
        self.assertEqual(metrics['eliminated_barriers'], 40)
        self.assertAlmostEqual(metrics['eliminated_aql_us'], 360.0)
        self.assertGreater(metrics['speedup_x'], 1.009)
        names = {c['name'] for c in proof['proof_checks'] if c['passed']}
        for check in ('fusion_union_vgpr', 'fusion_union_lds', 'fusion_union_text',
                      'fusion_stream_tier', 'fusion_launch_elimination',
                      'fusion_hbm_roundtrip', 'fusion_roundtrip_us',
                      'fusion_aql_elimination', 'fusion_step_delta',
                      'fusion_saving_within_target', 'queue_bound'):
            self.assertIn(check, names)

    def test_fusion_negative_controls(self):
        def rejected(mutate, failed_name=None):
            q = read(FUSION)
            mutate(q)
            res = prove(q)
            self.assertEqual(res['verdict'], 'DISPROVED', q)
            if failed_name:
                self.assertIn(failed_name, [c['name'] for c in res['proof_checks'] if not c['passed']])
        f = lambda q: q['fusion_chain']
        rejected(lambda q: f(q).update(eliminated_hbm_bytes=9830401), 'fusion_hbm_roundtrip')
        rejected(lambda q: q['kernels'][0].update(vgpr=77), 'fusion_union_vgpr')
        rejected(lambda q: q['kernels'][0].update(text_bytes=20000), 'l1i_bound[vj_ds41_fitq_t3_gu_m12_act_fused]')
        rejected(lambda q: f(q).update(eliminated_launches=41), 'fusion_launch_elimination')
        rejected(lambda q: f(q).update(roundtrip_us=999.0), 'fusion_roundtrip_us')
        rejected(lambda q: q.update(expected_step_ms_delta=-5.0), 'fusion_step_delta')
        rejected(lambda q: q['fusion_chain'].update(source_buckets=['vj_ds41_fitq_t3_gu_m', 'nope']),
                 'fusion_target_measured')


class AsyncBar0Proof(unittest.TestCase):
    def test_async_example_proved_with_overlap_formula(self):
        rc, data = run_cli('prove', '--hw', H, '--model', M, '--proposal', str(ASYNC))
        self.assertEqual((rc, data['verdict']), (0, 'PROVED'), data)
        metrics = data['proof']['metrics']
        self.assertAlmostEqual(metrics['bar0_wire_us'], 1000.0)
        self.assertAlmostEqual(metrics['bar0_sync_us'], 12.0)
        self.assertAlmostEqual(metrics['bar0_us'], 1012.0)
        self.assertAlmostEqual(metrics['serial_us'], 2212.0)
        self.assertAlmostEqual(metrics['overlapped_us'], 1200.0)
        self.assertAlmostEqual(metrics['overlap_savings_us'], 1012.0)
        self.assertEqual(metrics['overlap_savings_us'],
                         metrics['serial_us'] - metrics['overlapped_us'])
        self.assertAlmostEqual(metrics['max_epoch'], 2)
        self.assertEqual(metrics['epoch_limit'], 1 << 29)

    def test_async_negative_controls(self):
        def rejected(mutate, failed_name):
            q = read(ASYNC)
            mutate(q)
            res = prove(q)
            self.assertEqual(res['verdict'], 'DISPROVED', q)
            self.assertIn(failed_name, [c['name'] for c in res['proof_checks'] if not c['passed']])
        ab = lambda q: q['async_bar0_overlap']
        eo = lambda q: q['async_bar0_overlap']['epoch_ordering']
        rejected(lambda q: ab(q).update(bar0_us=999.0), 'async_bar0_wire')
        rejected(lambda q: ab(q).update(overlap_savings_us=500.0), 'async_savings_us')
        rejected(lambda q: eo(q).update(poll_ge_not_eq=False), 'bar0_epoch_protocol')
        rejected(lambda q: eo(q).update(sticky_abort=False), 'bar0_epoch_protocol')
        rejected(lambda q: eo(q).update(threadfence_system_before_flag=False), 'bar0_epoch_protocol')
        rejected(lambda q: eo(q).update(base_epoch=(1 << 29) - 1, in_flight_epochs=2), 'bar0_epoch_no_wrap')
        rejected(lambda q: eo(q).update(ring_tiles=65), 'bar0_ring_bound')
        rejected(lambda q: eo(q).update(host_timeout_ms=10001), 'bar0_timeout_bound')
        rejected(lambda q: q.update(expected_step_ms_delta=-0.5), 'async_step_delta')
        rejected(lambda q: ab(q).update(target_buckets=['vj_ds41_verify_wob_ar_v6_m12']), 'amdahl_roi')


class PhraseMtpProof(unittest.TestCase):
    def test_phrase_example_proved_with_exact_acceptance_and_cost(self):
        rc, data = run_cli('prove', '--hw', H, '--model', M, '--proposal', str(PHRASE))
        self.assertEqual((rc, data['verdict']), (0, 'PROVED'), data)
        metrics = data['proof']['metrics']
        self.assertAlmostEqual(metrics['baseline_accept'], 2.4)
        self.assertAlmostEqual(metrics['phrase_accept'], 3.0)
        self.assertAlmostEqual(metrics['accept_multiplier'], 1.25)
        self.assertEqual(metrics['verify_budget_M'], 4)
        self.assertEqual(metrics['baseline_M'], 3)
        self.assertAlmostEqual(metrics['verify_cost_delta_ms'], 1.2367162509536835, places=9)
        self.assertGreater(metrics['speedup_x'], 1.20)

    def test_phrase_negative_controls(self):
        def rejected(mutate, failed_name):
            q = read(PHRASE)
            mutate(q)
            res = prove(q)
            self.assertEqual(res['verdict'], 'DISPROVED', q)
            self.assertIn(failed_name, [c['name'] for c in res['proof_checks'] if not c['passed']])
        pm = lambda q: q['phrase_mtp']
        rejected(lambda q: q.update(expected_accepted=3.1), 'phrase_accept_derived')
        rejected(lambda q: pm(q).update(verify_cost_delta_ms=0.0), 'verify_cost_derivation')
        rejected(lambda q: pm(q).update(verify_budget_M=3), 'phrase_verify_budget')
        rejected(lambda q: pm(q).update(verify_budget_M=65), 'phrase_verify_budget')
        rejected(lambda q: pm(q).update(draft_ms_delta=-0.1), 'draft_cost_nonneg')
        rejected(lambda q: q.update(expected_step_ms_delta=0.0), 'phrase_step_delta')
        rejected(lambda q: q['kernels'][0].update(delta_ms=-0.2), 'phrase_kernel_delta_zero[vj_ds41_verify_wob_ar_v6_m3]')
        rejected(lambda q: q.update(expected_dispatch_delta=1500, claims={'min_speedup': 1.10, 'max_dispatch_delta': 1500})
                 or pm(q).update(aql_packets_delta=1500), 'queue_bound')
        rejected(lambda q: q.update(expected_accepted=4.1) or
                 pm(q).update(phrase_histogram=[{'phrase_len': 5, 'steps': 10}], verify_budget_M=4),
                 'phrase_verify_budget')


class Compose(unittest.TestCase):
    def test_compose_mega_build_four_proposals(self):
        rc, data = run_cli('compose', str(FUSION), str(ASYNC), str(PHRASE), str(TAG))
        self.assertEqual((rc, data['verdict']), (0, 'PROVED'), data)
        self.assertEqual(data['conflicts'], [])
        self.assertTrue(data['lock_verified'])
        self.assertEqual(data['metrics']['proposal_count'], 4)
        # repeat128: disjoint fusion + async deltas compose additively
        rep = data['composed']['repeat128']
        exp_delta = (-0.37232306605465015) + (-1.012)
        self.assertAlmostEqual(rep['delta_ms'], exp_delta, places=12)
        self.assertAlmostEqual(rep['proposed_step_ms'], 39.745 + exp_delta, places=12)
        self.assertAlmostEqual(rep['speedup_x'], (39.745 / (39.745 + exp_delta)), places=12)
        # prose64: phrase acceptance multiplier 1.25 and verify cost added to step
        pro = data['composed']['prose64']
        self.assertAlmostEqual(pro['accepted_multiplier'], 1.25)
        self.assertAlmostEqual(pro['proposed_accepted'], 3.0)
        self.assertGreater(pro['speedup_x'], 1.20)
        # tag_h128_w38 legacy proposal composes orthogonally
        tag = data['composed']['tag_h128_w38']
        self.assertAlmostEqual(tag['proposed_step_ms'], 16.781 - 0.18)
        # aggregate is geometric mean of the three workload speedups
        import math
        geo = math.exp(sum(math.log(data['composed'][w]['speedup_x'])
                           for w in data['composed']) / len(data['composed']))
        self.assertAlmostEqual(data['aggregate']['composed_speedup_x'], geo, places=12)
        # deterministic JSON
        rc2, data2 = run_cli('compose', str(FUSION), str(ASYNC), str(PHRASE), str(TAG))
        self.assertEqual(rc2, 0)
        self.assertEqual(data, data2)

    def test_compose_conflicts_and_budget_failures(self):
        fusion = read(FUSION)
        asyncp = read(ASYNC)
        phrase = read(PHRASE)

        # target bucket overlap + duplicate kernel conflict
        dup = deepcopy(fusion)
        dup['id'] = 'fusion_overlap_clone'
        dup['flags'] = [{'name': 'VEGAJET_DS41_FUSED_GU_ACT', 'value': '1'}]
        res = compose.compose_proposals(*BUNDLE, [fusion, dup])
        self.assertEqual(res['verdict'], 'DISPROVED')
        self.assertIn('target_overlap', [c['type'] for c in res['conflicts']])

        # conflicting flag value across otherwise compatible proposals
        conflict_flag = deepcopy(phrase)
        conflict_flag['flags'] = [{'name': 'VEGAJET_DS41_FUSED_GU_ACT', 'value': '0'}]
        res = compose.compose_proposals(*BUNDLE, [fusion, conflict_flag])
        self.assertEqual(res['verdict'], 'DISPROVED')
        self.assertIn('flag_conflict', [c['type'] for c in res['conflicts']])

        # conflicting kernel resource claims
        kernel_conflict = deepcopy(phrase)
        kernel_conflict['id'] = 'phrase_kernel_conflict'
        kernel_conflict['kernels'][0]['name'] = fusion['kernels'][0]['name']
        kernel_conflict['kernels'][0]['vgpr'] = 44
        res = compose.compose_proposals(*BUNDLE, [fusion, kernel_conflict])
        self.assertEqual(res['verdict'], 'DISPROVED')
        self.assertIn('kernel_conflict', [c['type'] for c in res['conflicts']])

        # combined VRAM overflow: each fits alone, sum overflows
        headroom = eq.calc_vram_admission(HW, MODEL, MODEL['resident_ledger']['min_m'],
                                          MODEL['resident_ledger']['row_bytes'], 0)['headroom_bytes']
        half = headroom // 2 + 1
        a, b = deepcopy(fusion), deepcopy(asyncp)
        a['extra_vram_bytes'] = half
        b['extra_vram_bytes'] = half
        self.assertEqual(prove(a)['verdict'], 'PROVED')
        self.assertEqual(prove(b)['verdict'], 'PROVED')
        res = compose.compose_proposals(*BUNDLE, [a, b])
        self.assertEqual(res['verdict'], 'DISPROVED')
        self.assertIn('composed_vram', [c['name'] for c in res['proof_checks'] if not c['passed']])
        self.assertFalse(res['vram']['fits'])

        # disproved proposal poisons compose
        res = compose.compose_proposals(*BUNDLE, [read(RAW)])
        self.assertEqual(res['verdict'], 'DISPROVED')
        self.assertIn('proposal_proved[disproved_raw_down_h128]',
                      [c['name'] for c in res['proof_checks'] if not c['passed']])

        # declared conflicts_with
        a, b = deepcopy(fusion), deepcopy(phrase)
        b['conflicts_with'] = [a['id']]
        res = compose.compose_proposals(*BUNDLE, [a, b])
        self.assertIn('declared_conflict', [c['type'] for c in res['conflicts']])

    def test_compose_two_acceptance_changes_conflict(self):
        p1 = read(PHRASE)
        p2 = deepcopy(p1)
        p2['id'] = 'phrase_mtp_prose64_M4_dup'
        p2['flags'] = [{'name': 'VEGAJET_DS41_PHRASE_MTP', 'value': '1'}]
        res = compose.compose_proposals(*BUNDLE, [p1, p2])
        self.assertEqual(res['verdict'], 'DISPROVED')
        types = [c['type'] for c in res['conflicts']]
        self.assertIn('target_overlap', types)
        self.assertIn('acceptance_conflict', types)


class FormalRadicalExtension(unittest.TestCase):
    def test_formal_schema_and_fusion_family(self):
        proc = subprocess.run([sys.executable, '-B', ROOT / 'engine' / 'formal_prover.py', 'schema'],
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0)
        doc = json.loads(proc.stdout)
        for field in ('kind', 'fusion_chain', 'async_bar0_overlap', 'phrase_mtp'):
            self.assertIn(field, doc['schema'])
        # End-to-end exact-rational fusion proof through formal_prover.py.
        plan = MODEL['resident_ledger']
        eff = eq.calc_occupancy(HW, 40, 48, 4608, 512)['hbm_efficiency']
        inter = 12 * 5120 * 2 * 2 * 40
        rt_us = inter / (float(HW['min_gpu_hbm_bw_gbs']) * eff * 1000)
        aql_us = (40 + 80) * HW['launch_overhead']['aql_launch_us']
        saving = -(rt_us + aql_us) / 1000
        proposal = {
            'schema': 'vj-formal-proposal/1', 'kind': 'fusion_chain',
            'id': 'formal_fusion_test', 'title': 'Formal radical fusion family test',
            'baseline': {'tok_s': 'w33_anchors:workloads.repeat128.tok_s',
                         'step_ms': 'w33_anchors:workloads.repeat128.step_ms',
                         'passes_per_step': 1},
            'target': {'profile': 'w33_anchors:tag_mri_raw_m1_h128_w38.median_sample',
                       'kernels': ['vj_ds41_raw_wob_mega'], 'units': 'absolute', 'overheads': []},
            'change': {'kernel_delta_ms': saving,
                       'accepted_per_step': 'w33_anchors:workloads.repeat128.accepted_tokens'},
            'kernels': [
                {'name': 'formal_fused_kernel', 'gate_class': 'stream', 'vgpr': 40, 'sgpr': 48,
                 'vgpr_spill_count': 0, 'sgpr_spill_count': 0, 'private_segment_bytes': 0,
                 'text_bytes': 16000, 'lds_bytes': 4608,
                 'baseline': {'calls_per_pass': 40, 'grid_wgs': 1536, 'active_wgs': 1536},
                 'proposed': {'calls_per_pass': 40, 'grid_wgs': 1536, 'active_wgs': 1536}},
                {'name': 'vj_ds41_raw_wob_mega', 'gate_class': 'stream', 'vgpr': 40, 'sgpr': 40,
                 'vgpr_spill_count': 0, 'sgpr_spill_count': 0, 'private_segment_bytes': 0,
                 'text_bytes': 9000, 'lds_bytes': 128,
                 'baseline': {'calls_per_pass': 1, 'grid_wgs': 512, 'active_wgs': 512},
                 'proposed': {'calls_per_pass': 1, 'grid_wgs': 512, 'active_wgs': 512}},
            ],
            'vram': {'M': 128, 'reserve_bytes': plan['ranks'][0]['reserve'],
                     'ranks': [{'rank': r['rank'], 'used_bytes': r['used'],
                                'stride_bytes': plan['row_bytes']} for r in plan['ranks']]},
            'claim': {'tok_s': 292.0},
            'fusion_chain': {
                'member_resources': [
                    {'name': 'vj_ds41_fitq_t3_gu_m', 'vgpr': 40, 'sgpr': 48, 'lds_bytes': 4608,
                     'dynamic_lds_bytes': 0, 'text_bytes': 10000, 'calls_per_step': 40},
                    {'name': 'vj_ds41_fitq_w4_gu_act', 'vgpr': 36, 'sgpr': 40, 'lds_bytes': 2048,
                     'dynamic_lds_bytes': 0, 'text_bytes': 8000, 'calls_per_step': 40},
                ],
                'intermediates': [{'name': 'bridge', 'shape': [12, 5120], 'dtype_bytes': 2,
                                   'copies': 2, 'calls_per_step': 40}],
                'eliminated_launches': 40, 'eliminated_barriers': 80,
                'eliminated_hbm_bytes': inter, 'roundtrip_us': rt_us,
                'eliminated_aql_us': aql_us, 'source_buckets': ['vj_ds41_fitq_t3_gu_m'],
            },
        }
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
            json.dump(proposal, fh)
            path = Path(fh.name)
        self.addCleanup(path.unlink)
        proc = subprocess.run([sys.executable, '-B', ROOT / 'engine' / 'formal_prover.py', 'prove',
                               '--specs-dir', str(ROOT / 'specs'), '--hw', H, '--model', M,
                               '--baseline', 'w33_anchors', '--proposal', str(path)],
                              capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out['verdict'], 'PROVED')
        radical_ids = {c['id'] for c in out['checks'] if c['family'] == '(g) radical'}
        self.assertIn('g1_fusion_union_vgpr', radical_ids)
        self.assertIn('g1_fusion_hbm_roundtrip', radical_ids)
        self.assertIn('g1_fusion_aql_us', radical_ids)


if __name__ == '__main__':
    unittest.main()
