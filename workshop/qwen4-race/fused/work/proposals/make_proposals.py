#!/usr/bin/env python3
"""Writes the Qwen4 proposals of the fused plan and runs them through the gate (CPU only).  make_proposals.py [--run]
Every number in a proposal carries MEASURED, DERIVED or ESTIMATE and its source, in `description` or the kernel's `notes`."""
import json, math, subprocess, sys
from pathlib import Path
R, HERE = Path('/srv/dev/projects/qwen4-race'), Path(__file__).resolve().parent
G = R/'gate/math_engine'
sys.path.insert(0, str(G))
sys.dont_write_bytecode = True
from engine import equations as eq, radical, registry
H, M, T = '3x_mi50_gfx906', 'qwen4_35b_a3b_udq4kxl_replica', 'qwen4_35b_a3b_udq4kxl_tp3'
W = 'decode_c1_mtp0_x1_n96_p32'
bundle = registry.load_bundle(H, M)
hw, wl = bundle.hw, bundle.baseline['workloads'][W]
BENCH = 'MEASURED claude/work/bench/kernels1_card1_1201.log (card 1, synthetic weights, median of 48)'
b = {}
for q in bundle.model['patterns']:
    if not q['drafter']:
        b.setdefault(q['pattern'].removeprefix('blk.N.').removesuffix('.weight'), []).append((q['count'], q['bytes_each']))
one = lambda k: b[k][0][1]
up = {n: x for n, x in b['ffn_up_exps']}
down = {n: x for n, x in b['ffn_down_exps']}
SH = one('ffn_up_shexp')
#      vgpr sgpr lds text kernarg grid ; metadata of the compiled objects (claude/build4, build2; neon build_v7, build_v8_test)
META = {'q4_gemv1_c2r1': (22, 32, 0, 584, 72, 3072), 'q4_gemv_out_t_m1_p2t2': (38, 47, 2432, 1560, 72, 256), 'q4_hc_down1': (22, 31, 16, 892, 64, 260),
        'q4_hc_up_m1_b2': (33, 46, 416, 2100, 72, 64), 'q4_gdn_t1_b2': (40, 75, 2076, 6968, 96, 32), 'q4_expert_down_k5_b1': (27, 40, 0, 936, 96, 128),
        'q4_expert_down_k6_b1': (29, 40, 0, 1104, 96, 128), 'q4_route': (33, 84, 1060, 2980, 48, 65), 'q4_gemv_m1': (29, 60, 1280, 1360, 72, 384),
        'q4_gdn_t1': (39, 87, 2076, 6880, 96, 32), 'q4_router_m1': (21, 20, 0, 616, 32, 65), 'q4_expert_up_k4': (27, 48, 128, 2032, 112, 144),
        'q4_expert_up_k5': (31, 48, 128, 2256, 112, 144), 'q4_gemv_m4': (39, 67, 5120, 1968, 72, 384),
        'site': (43, 52, 5856, 6840, 376, 60), 'site_ar': (43, 66, 5856, 8136, 376, 60), 'conv_gdn': (48, 64, 1536, 4096, 200, 32)}
HBM = {'q4_gemv_m1/2': 30*(one('attn_qkv_gate') + one('ssm_beta_alpha')), 'q4_gemv_out_m1/64': 40*one('attn_output'), 'q4_hc_down_m1/65': 81*one('hc_attn_down_inject'),
       'q4_hc_up_m1/64': 81*one('hc_attn_up'), 'q4_gdn_t1/32': 30*2*32*128*128*4, 'q4_expert_down_k5/128': 16*(down[16]//32 + SH),
       'q4_expert_down_k6/128': 24*(down[24]//32 + SH), 'q4_router_m1/65': 40*one('ffn_gate_inp'), 'q4_expert_up_k4/144': 24*(2*(up[24]//32) + 2*SH),
       'q4_expert_up_k5/144': 16*(2*(up[16]//32) + 2*SH)}
def row(bucket, meta, delta, notes, dispatches=None, hbm=None, ops=0, **kw):
    v, s, lds, text, ka, grid = META[meta]
    r = dict(name=bucket, abi=dict(kernarg_bytes=ka, hidden_block_count_x_offset=None), vgpr=v, sgpr=s, lds_bytes=lds, dynamic_lds_bytes=0, text_bytes=text,
             vgpr_spill_count=0, sgpr_spill_count=0, private_segment_fixed_size=0, uses_dynamic_stack=False,
             dispatches=dispatches or wl['kernels'][bucket]['calls'], block_size=256, grid=grid, active_wgs=grid,
             hbm_bytes=HBM[bucket] if hbm is None else hbm, ops_dp4a=ops, flops_fp16=0, flops_fp32=0, bar0_bytes=0, bar0_syncs=0, delta_ms=delta,
             notes=notes + f' Resources MEASURED from the compiled {meta} (text = size of the function); bytes DERIVED from the sealed tensor table.')
    return {**r, **kw}
def prop(id_, title, text, rows, dd=0, accepted=1.0, delta=None, **kw):
    return dict(schema_version='2.0', id=id_, title=title, workload=W, scope='step', description=text, expected_accepted=accepted, kernels=rows,
                expected_step_ms_delta=math.fsum(r['delta_ms'] for r in rows) if delta is None else delta, expected_dispatch_delta=dd,
                claims=dict(min_speedup=1.0, max_dispatch_delta=dd), M=kw.pop('M', 1), **kw)
P = {}
# 1. fast short products
fast = [('q4_gemv_m1/2', 'q4_gemv1_c2r1', 30, 57.3, 27.8), ('q4_gemv_out_m1/64', 'q4_gemv_out_t_m1_p2t2', 40, 33.8, 19.8), ('q4_hc_down_m1/65', 'q4_hc_down1', 81, 13.1, 5.0),
        ('q4_hc_up_m1/64', 'q4_hc_up_m1_b2', 81, 15.0, 10.9), ('q4_gdn_t1/32', 'q4_gdn_t1_b2', 30, 23.2, 18.9),
        ('q4_expert_down_k5/128', 'q4_expert_down_k5_b1', 16, 11.0, 9.0), ('q4_expert_down_k6/128', 'q4_expert_down_k6_b1', 24, 13.0, 10.9)]
P['fast_products'] = prop('q4-fast-products', 'Faster short products, same launches',
    'One card. Time saved per launch = old minus new median, ' + BENCH + '; times launches per step: DERIVED. Assumes the gain carries over to real weights and the whole step.',
    [row(k, n, -c*(old - new)/1000, f'New kernel {n}: {old} -> {new} us per launch, {BENCH}; x {c} = DERIVED.') for k, n, c, old, new in fast])
# 2. router + choice
HBM['q4_route'] = HBM['q4_router_m1/65']
launch = lambda after, before: (eq.launch_us(hw, after) - eq.launch_us(hw, before))/1000
P['route_as_planned'] = prop('q4-route-as-planned', 'Router and choice in one launch, 8.0 us as in plan_fused.py',
    'One card. 5.3 + 11.2 us apart ' + BENCH + '; 8.0 us merged is an ESTIMATE of plan250/plan_fused.py without a measurement.',
    [row('q4_route', 'q4_route', -40*(5.3 + 11.2 - 8.0)/1000, 'Claim: ESTIMATE 8.0 us per merged launch.', 40)], -40)
P['route_launches_only'] = prop('q4-route-launches-only', 'Router and choice in one launch, only the launch is saved',
    'One card. 40 launches fewer x 4.5 us (gate constant; 4.1 us MEASURED for an almost empty launch in first.log): DERIVED.',
    [row('q4_route', 'q4_route', launch(40, 80), 'Claim: DERIVED by the gate formula.', 40)], -40)
# 3. convolution + delta network
members = [dict(name='vj_q4_lin_conv', vgpr=31, sgpr=28, lds_bytes=8, dynamic_lds_bytes=0, text_bytes=1280, calls_per_step=30),
           dict(name='vj_q4_lin_gdn_m1', vgpr=42, sgpr=48, lds_bytes=528, dynamic_lds_bytes=0, text_bytes=3120, calls_per_step=30)]
r = row('vj_q4_lin_conv_gdn_m1', 'conv_gdn', 0.0, 'Neon Opt 2a.', 30, HBM['q4_gdn_t1/32'])
r['notes'] = 'Neon Opt 2a. No compiled object was found, so VGPR, SGPR, LDS (1.5 KB in PLAN250.md) and text are ESTIMATES.'
eff = eq.calc_occupancy(hw, r['vgpr'], r['sgpr'], r['lds_bytes'], 256)['hbm_efficiency']
trip = 30*2*8192*4
trip_us = float(radical.Q(trip)/(radical.Q(hw['min_gpu_hbm_bw_gbs'])*radical.Q(eff)*1000))
r['delta_ms'] = -(trip_us + 30*4.5)/1000
P['conv_gdn'] = prop('q4-conv-gdn', 'Convolution inside the delta network',
    'One card. Neon Opt 2a: 30 launches fewer (DERIVED, gate 4.5 us each) and no write + read of q, k, v (30 x 32 KiB, DERIVED). Saving compared with Neon\'s own older engine, which has not been timed.',
    [r], -30, kind='fusion_chain', fusion_chain=dict(member_resources=members, intermediates=[dict(name='q, k, v after the convolution', shape=[8192], dtype_bytes=4, copies=2, calls_per_step=30)],
        eliminated_launches=30, eliminated_barriers=0, eliminated_hbm_bytes=trip, roundtrip_us=trip_us, eliminated_aql_us=135.0, source_buckets=['vj_q4_lin_conv', 'q4_gdn_t1/32']))
# 4. product + residual + norm + mix down (one card: no exchange)
site = wl['kernels']['vj_q4_site_hc_down_m1']
kw = dict(dispatches=80, hbm=site['plan']['min_hbm_bytes'], ops=site['plan']['min_ops_dp4a'])
P['site_as_planned'] = prop('q4-site-as-planned', 'Product, residual, norm and next mix down in one launch, saving as in Neon Opt 4',
    'One card, so without the exchange and its 0.28 ms. Neon PLAN250.md Opt 4: 160 launches x 4.0 us, 160 waits x 0.5 us, 0.04 ms from the L2: ESTIMATE. The real count is 158 launches (DERIVED).',
    [row('vj_q4_site_hc_down_m1', 'site', -0.60, 'Largest needs of the three kernels of vj_q4_tp3_fused.co. Claim: ESTIMATE.', **kw)], -158)
P['site_launches_only'] = prop('q4-site-launches-only', 'Product, residual, norm and next mix down in one launch, only launches are saved',
    'One card, without the exchange. 158 launches fewer x 4.5 us (gate constant): DERIVED. Waits on the card (2 x 0.5 us x 80, ESTIMATE by Neon) are not charged by the gate.',
    [row('vj_q4_site_hc_down_m1', 'site', launch(80, site['calls']), 'Largest needs of the three kernels of vj_q4_tp3_fused.co. Claim: DERIVED by the gate formula.', **kw)], -158)
# 5. stages started ahead
ahead = [('q4_gemv_m1/2', 'q4_gemv_m1', 30), ('q4_gdn_t1/32', 'q4_gdn_t1', 30), ('q4_router_m1/65', 'q4_router_m1', 40), ('q4_expert_up_k4/144', 'q4_expert_up_k4', 24), ('q4_expert_up_k5/144', 'q4_expert_up_k5', 16)]
P['stages_ahead'] = prop('q4-stages-ahead', 'Next stage loads its weights while it waits',
    'One card, the four stages per layer of plan_fused.py. 4.1 us is MEASURED (q4_norm, first.log), 2.3 us is ASSUMED: the 1.8 us per stage are an ESTIMATE.',
    [row(k, n, -1.8*c/1000, f'1.8 us x {c} stages: ESTIMATE.') for k, n, c in ahead])
# 6. three drafts
mtp = bundle.baseline['workloads']['decode_c1_mtp3_x1_n96_p32']
delta = mtp['step_ms'] - wl['step_ms']
v = META['q4_gemv_m4']
eff = eq.calc_occupancy(hw, v[0], v[1], v[2], 256)['hbm_efficiency']
verify = float(radical.phrase_verify_cost_ms(hw, bundle.model, 4, eff)[0] - radical.phrase_verify_cost_ms(hw, bundle.model, 1, eff)[0])
P['mtp3'] = prop('q4-mtp3', 'Three drafts per step',
    f'One card. 96 tokens in 30 steps = 3.20 and {mtp["step_ms"]:.2f} ms per step: MEASURED, one run of one chat (first.log). Step cost +{delta:.3f} ms = MEASURED difference; the gate formula explains '
    f'{verify:.3f} ms of it, the rest is booked as draft cost. The spread of the phrase lengths was not logged: 24 x 3 + 6 x 4 is an ESTIMATE that only keeps the measured mean. '
    '66 more launches: DERIVED from q4_model.hpp (22 per draft).',
    [row('q4_gemv_m1/2', 'q4_gemv_m4', 0.0, 'Verify step runs the four-row kernels of build2.')], 66, 3.2, delta, M=4, kind='phrase_mtp',
    phrase_mtp=dict(phrase_histogram=[dict(phrase_len=3, steps=24), dict(phrase_len=4, steps=6)], verify_budget_M=4, baseline_M=1, verify_cost_delta_ms=verify,
                    draft_ms_delta=delta - verify, aql_packets_delta=66, target_buckets=['q4_expert_up_k4/144', 'q4_expert_up_k5/144', 'q4_expert_down_k5/128', 'q4_expert_down_k6/128']))
# 7. three cards: with the exchange
P['tp3_site_exchange'] = prop('q4-tp3-site-exchange', 'Product, exchange, residual, norm and next mix down in one launch on three cards',
    'Neon Opt 4 with the exchange: 0.88 ms per step, ESTIMATE. Exchange 9.8 us MEASURED in the Nano engine, 6.0 us overlapped is an ESTIMATE. No three-card run of Qwen4 exists, so there is nothing to compare with.',
    [row('vj_q4_site_hc_down_m1', 'site_ar', -0.88, 'Claim: ESTIMATE.', dispatches=80, hbm=0)], -158)
for name, p in P.items():
    (HERE/f'{name}.json').write_text(json.dumps(p, indent=1) + '\n')
if '--run' in sys.argv:
    def gate(*args):
        q = subprocess.run([sys.executable, '-B', str(G/'cli/vj_math_cli.py'), *args], capture_output=True, text=True)
        return q.returncode, json.loads(q.stdout)
    def short(rc, d):
        m = d.get('proof', d).get('metrics') or {}
        c = (d.get('composed') or {}).get(W, {})
        pick = lambda k: m.get(k) if m.get(k) is not None else c.get(k)
        return dict(exit=rc, verdict=d['status'], step_ms=pick('proposed_step_ms'), tok_s=pick('proposed_tok_s'),
                    failed=[f"{x['name']}: {x['reason']}" for x in d.get('proof', d).get('proof_checks', []) if not x['passed']], error=d.get('error'))
    out = {'replica': {}, 'tp3': {}, 'compose': {}}
    f = lambda n: str(HERE/f'{n}.json')
    for n in P:
        for key, model in (('replica', M), ('tp3', T)):
            if key == 'tp3' or n != 'tp3_site_exchange':
                out[key][n] = short(*gate('prove', '--hw', H, '--model', model, '--proposal', f(n)))
    good = [n for n, x in out['replica'].items() if x['verdict'] == 'PROVED']
    sets = {'plan as claimed': ['fast_products', 'route_as_planned', 'conv_gdn', 'site_as_planned', 'stages_ahead', 'mtp3'],
            'launch savings only': ['fast_products', 'route_launches_only', 'conv_gdn', 'site_launches_only', 'stages_ahead', 'mtp3'], 'proved alone': good}
    for n, names in sets.items():
        out['compose'][n] = dict(members=names, **short(*gate('compose', '--hw', H, '--model', M, *map(f, names))))
    out['compose']['tp3'] = short(*gate('compose', '--hw', H, '--model', T, *map(f, sets['plan as claimed'])))
    (HERE/'results.json').write_text(json.dumps(out, indent=1) + '\n')
    for k, rows in out.items():
        for n, x in rows.items():
            print(k, n, x['exit'], x['verdict'], x['step_ms'], x['tok_s'], x['error'] or '')
            for y in x['failed']:
                print('     ', y[:260])
