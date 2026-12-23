#!/usr/bin/env python3
"""Rung 1/2 Iron Rule upgrade: dynamic-k byte scaling, the bounded-quality tier channel,
T3 -> Q2 re-quantisation proofs and the dense TP3 byte-diet audit (opus_rung12)."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import bounded, compose, equations as eq, prover, registry, schema

H, M = '3x_mi50_gfx906', 'ds41_giga_fitq_tp3'
BUNDLE = registry.load_bundle(H, M)
HW, MODEL, BASE = BUNDLE
TAG = ROOT / 'examples' / 'proved_kd_plus_trunk_mega.json'
SHA = 'ab' * 32
ROUTED = ['vj_ds41_fitq_t3_gu_hdr', 'vj_ds41_fitq_gu_bridge_m', 'vj_ds41_fitq_raw_down_h128']
# Lifted from the gated objects (tools/hsaco_to_math_lifter.py): allocated VGPR/SGPR, LDS, .text.
DYNK_ROWS = [
    # name, kernarg, vgpr, sgpr, lds, text, block, grid (48 x 6 / 1 x 6 / 40 x 6), hbm per step
    ('vj_ds41_fitq_t3_gu_dynk', 112, 36, 48, 4608, 14924, 256, 288, 6 * 40 * 2 * 1476096),
    ('vj_ds41_fitq_gu_bridge_dynk', 80, 24, 48, 64, 4056, 384, 6, 6 * 40 * 2 * 768 * 4),
    ('vj_ds41_fitq_raw_down_h128_dynk', 96, 40, 48, 4608, 10596, 256, 240, 6 * 40 * 1484800),
]


def row(name, ka, vgpr, sgpr, lds, text, block, grid, hbm, k_eff=None, delta=0.0):
    r = dict(name=name, abi=dict(kernarg_bytes=ka, hidden_block_count_x_offset=None), vgpr=vgpr,
             sgpr=sgpr, lds_bytes=lds, dynamic_lds_bytes=0, text_bytes=text, vgpr_spill_count=0,
             sgpr_spill_count=0, private_segment_fixed_size=0, uses_dynamic_stack=False,
             dispatches=40, block_size=block, grid=grid, active_wgs=grid, hbm_bytes=hbm,
             ops_dp4a=hbm // 2, flops_fp16=0, flops_fp32=0, bar0_bytes=0, bar0_syncs=0, delta_ms=delta)
    if k_eff is not None:
        r['k_eff'] = k_eff
    return r


EVIDENCE = dict(kl_nats=0.0142, top1_agreement=0.981, eval_tokens=8192, source='live_teacher_forced',
                reference_arm='raw_m1_base', artifact_sha256=SHA)


def bounded_proposal(k_eff=4.5, to_eta=None, tier='q2_kl_002', evidence=None, k_source='live_counter',
                     eta_source='silicon_bench', min_speedup=1.0):
    dk = None if k_eff is None else dict(k_min=2, threshold=0.8, k_eff_mean=k_eff, source=k_source,
                                         tokens=8192, renorm=True)
    fr = None if to_eta is None else dict(from_format='t3', to_format='q2', to_eta=to_eta,
                                          eta_source=eta_source, artifact_sha256=SHA)
    f, _ = bounded.scale_factor(dk, fr)
    wl = BASE['workloads']['raw_m1']
    grid = None if dk is None else {b: int((r[7] * (1 - bounded.Q(k_eff) / 6))) for b, r in zip(ROUTED, DYNK_ROWS)}
    rows = bounded.derive_delta_ms(HW, wl, ROUTED, f, grid)
    deltas = [float(rows[b]['delta_ms']) for b in ROUTED]
    total = float(sum(rows[b]['delta_ms'] for b in ROUTED))
    kernels = [row(*spec, k_eff=k_eff, delta=d) for spec, d in zip(DYNK_ROWS, deltas)]
    bq = dict(evidence=dict(EVIDENCE if evidence is None else evidence), routed_buckets=list(ROUTED),
              derived_delta_ms=total)
    if dk:
        bq['dynamic_k'] = dk
    if fr:
        bq['format_requant'] = fr
    return dict(schema_version='2.0', id=f'rung12-k{k_eff}-eta{to_eta}', title='rung 1/2 bounded',
                workload='raw_m1', scope='step', expected_step_ms_delta=total, expected_accepted=1.0,
                expected_dispatch_delta=0, claims=dict(min_speedup=min_speedup, max_dispatch_delta=0),
                kernels=kernels, quality_tier=tier, bounded_quality=bq)


def prove(p):
    return prover.prove_proposal(*BUNDLE, p)


def failed(result):
    return {c['name'] for c in result['proof_checks'] if not c['passed']}


class DynkEquations(unittest.TestCase):
    def test_routed_bytes_scale_with_k_eff(self):
        self.assertEqual(eq.dynk_routed_bytes(6_000_000, 6), 6_000_000)
        self.assertEqual(eq.dynk_routed_bytes(6_000_000, 4.5), 4_500_000)
        self.assertEqual(eq.dynk_routed_bytes(6_000_000, 2), 2_000_000)
        for bad in (0, -1, 6.5, float('nan'), True, '4'):
            with self.assertRaises(ValueError):
                eq.dynk_routed_bytes(6_000_000, bad)

    def test_kernel_time_k_eff(self):
        base = row(*DYNK_ROWS[0])
        t6 = eq.calc_kernel_time_us(HW, base)
        self.assertNotIn('k_eff', t6)  # legacy rows: output unchanged
        t3 = eq.calc_kernel_time_us(HW, dict(base, k_eff=3))
        self.assertAlmostEqual(t3['t_hbm_us'], t6['t_hbm_us'] / 2, places=9)
        self.assertAlmostEqual(t3['t_valu_us'], t6['t_valu_us'] / 2, places=9)
        self.assertEqual(t3['t_launch_us'], t6['t_launch_us'])  # launches never scale
        self.assertEqual(t3['hbm_bytes_effective'], base['hbm_bytes'] / 2)
        self.assertEqual(t6['format_eta_cap'], eq.SILICON_FORMAT_ETA_CAP['t3'])

    def test_quality_tiers(self):
        self.assertEqual(set(eq.QUALITY_TIERS), {'lossless', 'q1_kl_001', 'q2_kl_002', 'q4_kl_0035'})
        self.assertEqual(eq.quality_tier('q1_kl_001')['kl_max_nats'], 0.010)
        self.assertEqual(eq.quality_tier('q4_kl_0035')['top1_min'], 0.96)
        self.assertTrue(eq.quality_admits('q2_kl_002', 0.02, 0.975))
        self.assertFalse(eq.quality_admits('q2_kl_002', 0.0201, 0.99))
        self.assertFalse(eq.quality_admits('q1_kl_001', 0.005, 0.98))
        self.assertTrue(eq.quality_admits('lossless', 0.0, 1.0))
        with self.assertRaises(ValueError):
            eq.quality_tier('q3')


class Schema(unittest.TestCase):
    def test_kind_enum_and_legacy_unchanged(self):
        self.assertEqual(set(schema.PROPOSAL_SCHEMA['properties']['kind']['enum']),
                         {'kernel_delta', 'fusion_chain', 'async_bar0_overlap', 'phrase_mtp'})
        legacy = schema.strict_loads(TAG.read_bytes())
        self.assertEqual(schema.normalize_proposal(deepcopy(legacy)), legacy)
        proof = prove(legacy)
        self.assertNotIn('scoreboard', proof)
        self.assertNotIn('quality_tier', proof)
        self.assertEqual(bounded.scoreboard(proof), ('lossless', 'lossless'))

    def test_channel_rules(self):
        p = bounded_proposal()
        self.assertEqual(schema.normalize_proposal(deepcopy(p)), p)
        q = deepcopy(p); q['quality_tier'] = 'lossless'
        with self.assertRaisesRegex(ValueError, 'non-lossless'):
            schema.normalize_proposal(q)
        q = deepcopy(p); del q['bounded_quality']
        with self.assertRaisesRegex(ValueError, 'requires a bounded_quality'):
            schema.normalize_proposal(q)
        q = deepcopy(p); del q['bounded_quality']; del q['quality_tier']
        with self.assertRaisesRegex(ValueError, 'k_eff'):
            schema.normalize_proposal(q)  # dynamic-k rows can never ride the lossless scoreboard
        q = deepcopy(p); q['quality_tier'] = 'q3_kl'
        with self.assertRaises(ValueError):
            schema.normalize_proposal(q)
        q = deepcopy(p); del q['bounded_quality']['dynamic_k']
        with self.assertRaisesRegex(ValueError, 'dynamic_k and/or format_requant'):
            schema.normalize_proposal(q)
        q = deepcopy(p); q['kind'] = 'fusion_chain'
        with self.assertRaises(ValueError):
            schema.normalize_proposal(q)
        # Disproofs, not exceptions, at the prover boundary.
        q = deepcopy(p); q['quality_tier'] = 'lossless'
        self.assertEqual(prove(q)['verdict'], 'DISPROVED')


class BoundedProofs(unittest.TestCase):
    def test_rung2a_dynk_proved_on_bounded_scoreboard(self):
        r = prove(bounded_proposal(k_eff=4.5))
        self.assertEqual(r['verdict'], 'PROVED', r['disproof_reasons'])
        self.assertEqual((r['scoreboard'], r['quality_tier']), ('bounded', 'q2_kl_002'))
        m = r['metrics']
        # Independent float check: routed work scales by 4.5/6, launches (3 x 40 x 4.5 us) do not.
        wl = BASE['workloads']['raw_m1']
        routed = sum(wl['kernels'][b]['total_ms'] for b in ROUTED)
        launch = 3 * 40 * HW['launch_overhead']['aql_launch_us'] / 1000
        empty = (72 + 1 + 60) * 40 * HW['launch_overhead']['empty_wg_launch_ns'] / 1e6
        self.assertAlmostEqual(m['delta_ms'], -(routed - launch) * 0.25 + empty, places=9)
        self.assertAlmostEqual(m['scale_factor'], 0.75)
        self.assertGreater(m['proposed_tok_s'], m['baseline_tok_s'])
        self.assertLessEqual(m['proposed_tok_s'], m['amdahl_max_tok_s'])

    def test_rung1_q2_requant_and_q3_combined(self):
        q2 = prove(bounded_proposal(k_eff=None, to_eta=0.85))
        self.assertEqual(q2['verdict'], 'PROVED', q2['disproof_reasons'])
        self.assertAlmostEqual(q2['metrics']['scale_factor'], 0.75 * 0.491581 / 0.85, places=12)
        both = prove(bounded_proposal(k_eff=4.5, to_eta=0.85))
        self.assertEqual(both['verdict'], 'PROVED', both['disproof_reasons'])
        self.assertAlmostEqual(both['metrics']['scale_factor'], 0.75 * 0.75 * 0.491581 / 0.85, places=12)
        self.assertGreater(both['metrics']['proposed_tok_s'], q2['metrics']['proposed_tok_s'])
        # Identity arm: k_eff = 6 changes nothing but still sits on the bounded board (it was
        # measured as such); a speed claim > 1 is then disproved.
        ident = prove(bounded_proposal(k_eff=6, min_speedup=1.01))
        self.assertIn('claim_speedup', failed(ident))

    def test_quality_budget_enforced(self):
        over = dict(EVIDENCE, kl_nats=0.021)
        self.assertEqual(failed(prove(bounded_proposal(evidence=over))), {'quality_kl'})
        self.assertEqual(prove(bounded_proposal(evidence=over, tier='q4_kl_0035'))['verdict'], 'PROVED')
        low = dict(EVIDENCE, top1_agreement=0.97)
        self.assertEqual(failed(prove(bounded_proposal(evidence=low))), {'quality_top1'})
        strict = prove(bounded_proposal(tier='q1_kl_001'))
        self.assertEqual(failed(strict), {'quality_kl', 'quality_top1'})
        for src in ('proxy', 'modeled'):
            self.assertEqual(failed(prove(bounded_proposal(evidence=dict(EVIDENCE, source=src)))),
                             {'quality_source'})
        few = dict(EVIDENCE, eval_tokens=1024)
        self.assertEqual(failed(prove(bounded_proposal(evidence=few))), {'quality_tokens'})

    def test_evidence_must_be_measured(self):
        self.assertEqual(failed(prove(bounded_proposal(k_source='synthetic'))), {'dynk_source'})
        self.assertEqual(failed(prove(bounded_proposal(k_eff=None, to_eta=0.85, eta_source='modeled'))),
                         {'requant_eta_source'})
        over_cap = prove(bounded_proposal(k_eff=None, to_eta=0.85))
        p = bounded_proposal(k_eff=None, to_eta=0.85)
        p['bounded_quality']['format_requant']['to_eta'] = 1.0
        self.assertEqual(prove(p)['verdict'], 'DISPROVED')  # declared deltas no longer match
        self.assertEqual(over_cap['verdict'], 'PROVED')

    def test_declared_numbers_must_match(self):
        p = bounded_proposal()
        p['expected_step_ms_delta'] *= 1.5
        self.assertIn('bounded_step_delta', failed(prove(p)))
        p = bounded_proposal()
        p['bounded_quality']['derived_delta_ms'] -= 0.1
        self.assertIn('bounded_derived_delta', failed(prove(p)))
        p = bounded_proposal()
        p['kernels'][0]['k_eff'] = 3.0
        self.assertIn('dynk_rows', failed(prove(p)))
        p = bounded_proposal()
        p['bounded_quality']['dynamic_k']['k_min'] = 5
        self.assertIn('dynk_k_range', failed(prove(p)))
        p = bounded_proposal()
        p['bounded_quality']['routed_buckets'][2] = 'no_such_bucket'
        self.assertEqual(prove(p)['verdict'], 'DISPROVED')

    def test_structural_gates_apply(self):
        p = bounded_proposal()
        p['kernels'][0]['text_bytes'] = 16385  # L1I cliff
        self.assertIn('l1i_bound[vj_ds41_fitq_t3_gu_dynk]', failed(prove(p)))
        p = bounded_proposal()
        p['kernels'][2]['vgpr_spill_count'] = 1
        self.assertIn('vgpr_spill_count[vj_ds41_fitq_raw_down_h128_dynk]', failed(prove(p)))


class Composition(unittest.TestCase):
    def test_bounded_scoreboard_is_separate(self):
        legacy = schema.strict_loads(TAG.read_bytes())
        only_lossless = compose.compose_proposals(*BUNDLE, [legacy])
        self.assertNotIn('scoreboard', only_lossless)
        one = compose.compose_proposals(*BUNDLE, [bounded_proposal()])
        self.assertEqual(one['verdict'], 'PROVED', one['disproof_reasons'])
        self.assertEqual((one['scoreboard'], one['quality_tier']), ('bounded', 'q2_kl_002'))
        two = compose.compose_proposals(*BUNDLE, [bounded_proposal(),
                                                  bounded_proposal(k_eff=None, to_eta=0.85)])
        self.assertEqual(two['verdict'], 'DISPROVED')
        self.assertTrue(any('joint quality' in r for r in two['disproof_reasons']))


class DenseByteDiet(unittest.TestCase):
    SITES = [
        dict(site='attn_input (wq_a + wkv)', patterns=['layers.N.attn.wq_a.weight', 'layers.N.attn.wkv.weight']),
        dict(site='hc_attn_fn', patterns=['layers.N.hc_attn_fn']),
        dict(site='hc_ffn_fn', patterns=['layers.N.hc_ffn_fn']),
        dict(site='router', patterns=['layers.N.ffn.gate.weight']),
        dict(site='indexer q', patterns=['layers.N.attn.indexer.wq_b.weight',
                                         'layers.N.attn.indexer.weights_proj.weight'], layers=8),
        dict(site='indexer k', patterns=['layers.N.attn.indexer.wk.weight'], layers=4),
        dict(site='compressor', patterns=['layers.N.attn.compressor.wkv.weight',
                                          'layers.N.attn.compressor.wgate.weight'], layers=4),
    ]

    def test_every_site_net_negative_at_live_ll_latency(self):
        rows = bounded.dense_shard_audit(HW, MODEL, self.SITES)
        self.assertTrue(all(r['verdict'] == 'NET_NEGATIVE' for r in rows), rows)
        total = sum(r['replicated_bytes_total'] for r in rows)
        # MOONSHOT_ULTRA_BUILD: 651.7 MB replicated active dense per rank (2/3 redundant: 434.5 MB).
        self.assertAlmostEqual(total / 1e6, 651.7, delta=0.6)
        saving = sum(r['saving_us_per_layer'] * r['layers'] for r in rows) / 1000
        cost = sum(r['collective_us_per_layer'] * r['layers'] for r in rows) / 1000
        self.assertAlmostEqual(saving, 0.5174, places=3)
        self.assertGreater(cost, 2 * saving)
        brk = rows[0]['break_even_bytes_per_layer']
        self.assertAlmostEqual(brk / 1e6, 12.8 * 839.709 * 1.5 / 1000, places=6)
        self.assertGreater(brk, max(r['replicated_bytes_per_layer'] for r in rows))

    def test_ideal_single_site_and_faster_collective(self):
        # Even a hypothetical single all-gather per layer for all 651.7 MB barely clears 12.8 us.
        union = [dict(site='all', patterns=sorted({p for s in self.SITES for p in s['patterns']}))]
        r = bounded.dense_shard_audit(HW, MODEL, union)[0]
        self.assertLess(abs(r['net_us_per_layer']), 1.0)
        # B1 LL collectives (5.2 us modeled) would flip the attention-input site only.
        rows = bounded.dense_shard_audit(HW, MODEL, self.SITES, collective_us=5.2)
        self.assertEqual([r['verdict'] for r in rows][:4],
                         ['NET_POSITIVE', 'NET_NEGATIVE', 'NET_NEGATIVE', 'NET_NEGATIVE'])
        gain_ms = rows[0]['net_ms_per_token']
        step = BASE['workloads']['raw_m1']['step_ms']
        self.assertLess(gain_ms / step, 0.15)  # below the Iron Rule Amdahl ROI floor

    def test_site_math(self):
        s = eq.dense_shard_site(HW, 9_000_000, tp=3)
        self.assertAlmostEqual(s['saved_bytes'], 6_000_000)
        self.assertAlmostEqual(s['saving_us'], 6_000_000 / (839.709 * 1000))
        self.assertEqual(s['collective_us'], 12.8)
        with self.assertRaises(ValueError):
            eq.dense_shard_site(HW, 1, tp=1)
        with self.assertRaises(ValueError):
            bounded.dense_shard_audit(HW, MODEL, [dict(site='x', patterns=['nope'])])


if __name__ == '__main__':
    unittest.main()
