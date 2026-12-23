#!/usr/bin/env python3
"""Rank VegaJet DS4.1 gfx906 kernels by static reconfiguration opportunity.

Reads the offline lifter catalog (full_ds41_lift.json) produced by
hsaco_to_math_lifter.py and emits ALL_DS41_OPPORTUNITIES.json with the top 25
kernels.  Purely static / offline: no GPU, no runtime, no repo writes.

Opportunity axes (from the task):
  (a) LDS occupancy headroom : wg_scenario.waves_per_cu < 20
      (concrete LDS reduction lever when wg_scenario.lds_target_bytes != null)
  (b) VGPR tier headroom     : 41 <= vgpr_count <= 48 -> <= 40
      (waves/SIMD 5 -> 6, waves/CU 20 -> 24; +20% occupancy tier)
  (c) L1I pressure           : text_bytes > 85% of 16 KiB per-CU L1I
  (d) latency/sync pressure  : low x4/wait (vmem_x4_loads > 0, waits > 0,
                               x4_per_wait < 1.8) OR s_barrier >= 5

Severity scores are clamped to [0, 1].  Each axis contributes 25% of the
100-point composite score; axis_count is reported and used after score as the
primary tie-breaker.
"""
import argparse
import json
from pathlib import Path
import sys

AXIS_NAMES = ('lds_occupancy', 'vgpr_tier', 'l1i_pressure', 'latency_or_barrier')
WEIGHT = 25.0  # equal weight per axis; total composite = 100 * mean(severity)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def analyze_kernel(hsaco, k):
    ir = k['math_ir']
    mix = k['instruction_mix']
    wg = ir['wg_scenario']
    head = ir['occupancy_headroom']

    vgpr = k['vgpr_count']
    waves_cu = wg['waves_per_cu']
    l1i_pct = ir['l1i_utilization_pct']
    x4_loads = mix['vmem_x4_loads']
    waits = mix['s_waitcnt_vmcnt0']
    x4_per_wait = ir['x4_per_wait']
    barriers = mix['s_barrier']

    # (a) LDS / occupancy headroom below 20 waves/CU.
    a_flag = waves_cu < 20
    a_score = clamp((20.0 - waves_cu) / 20.0) if a_flag else 0.0
    lds_limiter = wg['lds_target_bytes'] is not None

    # (b) VGPR 41-48 -> <=40 tier unlock.
    b_flag = bool(head['can_gain_tier']) and 41 <= vgpr <= 48
    b_score = 1.0 if b_flag else 0.0
    vgpr_drop = (vgpr - head['target_vgpr_cap']) if b_flag and head['target_vgpr_cap'] is not None else None

    # (c) L1I pressure above 85% of 16 KiB.
    c_flag = l1i_pct > 85.0
    c_score = clamp((l1i_pct - 85.0) / 15.0) if c_flag else 0.0

    # (d) low x4/wait or high barriers.  Guard x4/wait on actual x4 loads and
    # waits so zero-load kernels cannot look artificially "low".
    d_x4_flag = x4_loads > 0 and waits > 0 and x4_per_wait < 1.8
    d_x4_score = clamp((1.8 - x4_per_wait) / 1.8) if d_x4_flag else 0.0
    d_bar_flag = barriers >= 5
    d_bar_score = clamp((barriers - 4.0) / 16.0) if d_bar_flag else 0.0
    d_flag = d_x4_flag or d_bar_flag
    d_score = max(d_x4_score, d_bar_score)

    severities = [a_score, b_score, c_score, d_score]
    flags = [a_flag, b_flag, c_flag, d_flag]
    axis_count = sum(flags)
    score = WEIGHT * sum(severities)

    return {
        'hsaco': hsaco,
        'kernel': k['name'],
        'score': round(score, 3),
        'axis_count': axis_count,
        'flags': {
            'lds_occupancy': a_flag,
            'vgpr_tier': b_flag,
            'l1i_pressure': c_flag,
            'latency_or_barrier': d_flag,
            'low_x4_per_wait': d_x4_flag,
            'high_barriers': d_bar_flag,
        },
        'severity': {
            'lds_occupancy': round(a_score, 4),
            'vgpr_tier': round(b_score, 4),
            'l1i_pressure': round(c_score, 4),
            'latency_or_barrier': round(d_score, 4),
        },
        'metrics': {
            'vgpr_count': vgpr,
            'sgpr_count': k['sgpr_count'],
            'lds_bytes': k['lds_bytes'],
            'text_bytes': k['text_bytes'],
            'text_kib': round(k['text_bytes'] / 1024.0, 3),
            'l1i_utilization_pct': round(l1i_pct, 2),
            'waves_per_simd': k['waves_per_simd'],
            'waves_per_cu': waves_cu,
            'waves_per_wg': wg['waves_per_wg'],
            'threads_per_wg': wg['threads_per_wg'],
            'wg_source': wg['source'],
            'lds_limiter': lds_limiter,
            'lds_target_bytes': wg['lds_target_bytes'],
            'target_vgpr_cap': head['target_vgpr_cap'] if b_flag else None,
            'vgpr_drop': vgpr_drop,
            'vmem_x4_loads': x4_loads,
            's_waitcnt_vmcnt0': waits,
            'x4_per_wait': round(x4_per_wait, 3),
            's_barrier': barriers,
            'vmem_ops': ir['vmem_ops'],
            'valu_ops': ir['valu_ops'],
            'lds_ops': ir['lds_ops'],
            'total_instructions': mix['total_instructions'],
            'limiting_profile': ir['limiting_profile'],
            'reconfiguration_proposals': len(k['reconfiguration_proposals']),
        },
        'proposals': [p['lever'] for p in k['reconfiguration_proposals']],
    }


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lift', type=Path, default=here / 'full_ds41_lift.json')
    ap.add_argument('--out', type=Path, default=here / 'ALL_DS41_OPPORTUNITIES.json')
    ap.add_argument('--top', type=int, default=25)
    args = ap.parse_args(argv)

    lift = json.loads(args.lift.read_text())
    if lift.get('arch') != 'gfx906':
        raise SystemExit('expected gfx906 lifter catalog')

    all_rows = []
    for f in lift['files']:
        for k in f['kernels']:
            all_rows.append(analyze_kernel(f['hsaco'], k))

    triggered = [r for r in all_rows if r['axis_count'] > 0]
    triggered.sort(key=lambda r: (-r['score'], -r['axis_count'], r['hsaco'], r['kernel']))
    top = triggered[:args.top]
    for i, r in enumerate(top, 1):
        r['rank'] = i

    # Reorder keys so rank leads.
    top = [{'rank': r['rank'], **{k: v for k, v in r.items() if k != 'rank'}} for r in top]

    axis_totals = {name: sum(1 for r in all_rows if r['flags'][name]) for name in AXIS_NAMES}
    axis_totals['low_x4_per_wait'] = sum(1 for r in all_rows if r['flags']['low_x4_per_wait'])
    axis_totals['high_barriers'] = sum(1 for r in all_rows if r['flags']['high_barriers'])

    out = {
        'schema_version': '1.0',
        'source_catalog': args.lift.name,
        'source_catalog_file_count': lift.get('file_count'),
        'source_catalog_kernel_count': lift.get('kernel_count'),
        'arch': lift.get('arch'),
        'hw_id': lift.get('hw_id'),
        'scoring': {
            'weights_per_axis': WEIGHT,
            'composite': 'sum(25 * clamped_axis_severity); max 100',
            'axes': {
                'lds_occupancy': 'waves_per_cu < 20; severity=(20-waves_per_cu)/20',
                'vgpr_tier': '41<=vgpr<=48 and tier gain available; severity=1.0',
                'l1i_pressure': 'l1i_utilization_pct > 85; severity=(pct-85)/15 clamped',
                'latency_or_barrier': (
                    'max(low_x4, high_barriers); low_x4: x4_loads>0, waits>0, '
                    'x4_per_wait<1.8, severity=(1.8-x4w)/1.8; '
                    'high_barriers: s_barrier>=5, severity=(barriers-4)/16'
                ),
            },
            'tie_breakers': ['score desc', 'axis_count desc', 'hsaco asc', 'kernel asc'],
        },
        'summary': {
            'kernels_scanned': len(all_rows),
            'kernels_with_any_opportunity': len(triggered),
            'axis_counts': axis_totals,
            'multi_axis_kernels': sum(1 for r in all_rows if r['axis_count'] >= 2),
            'top_n': len(top),
        },
        'top_opportunities': top,
    }
    args.out.write_text(json.dumps(out, indent=2) + '\n')
    print(f'wrote {args.out}: {len(top)} ranked of {len(all_rows)} kernels '
          f'({len(triggered)} with >=1 axis)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
