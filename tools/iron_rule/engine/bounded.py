"""Rung 1/2 bounded-quality channel (opus_rung12): dynamic-k routing and T3 -> Q2 re-quantisation.

A bounded proof is a *separate scoreboard*. It can be PROVED, but its result always carries
`quality_tier` (never 'lossless') and `scoreboard='bounded'`, and composition never mixes two
bounded claims (their quality evidence would not cover the joint arm).

Speed model, per measured routed bucket b (total T_b ms, C_b calls):
    launch_b  = C_b * aql_launch_us                       (does not scale)
    work_b    = T_b - launch_b                           (scales)
    f         = (k_eff / 6) * (bpw_to / bpw_from) * (eta_from / eta_to)
    T_b'      = launch_b + work_b * f + empty_wg(dropped workgroups)
dynamic_k contributes k_eff / 6 (dropped slots read no tile: equations.dynk_routed_bytes);
format_requant contributes the byte ratio and the measured silicon eta ratio (eta_from is the
sealed SILICON_FORMAT_ETA_CAP of the source format, eta_to the bench_q2_streamer measurement).
All arithmetic is exact (Fraction); declared deltas must match the derivation.

Quality: model-level teacher-forced KL and top-1 agreement against the lossless reference arm,
>= QUALITY_MIN_EVAL_TOKENS tokens, from a measured source. Proxy or modeled quality, synthetic
E[k_eff] or a modeled eta are rejected: they may rank ideas, never prove them.
"""
from fractions import Fraction

from . import equations as eq
from .radical import (Checks, I, Q, _claim_checks, _finish_metrics, _plan_vram_checks, _queue_bound,
                      _result, _scope_check, _shared_acceptance, _structural_kernel_checks,
                      _target_buckets)
from .schema import get_workload

SCOREBOARD_LOSSLESS, SCOREBOARD_BOUNDED = 'lossless', 'bounded'


def scale_factor(dynamic_k=None, format_requant=None):
    """Exact routed work factor f and its parts (see module docstring)."""
    parts = {}
    f = Fraction(1)
    if dynamic_k is not None:
        k = Q(dynamic_k['k_eff_mean'], 'k_eff_mean')
        if not 0 < k <= eq.DYNK_TOP_K:
            raise ValueError('k_eff_mean out of range')
        parts['k_ratio'] = k / eq.DYNK_TOP_K
        f *= parts['k_ratio']
    if format_requant is not None:
        src, dst = format_requant['from_format'], format_requant['to_format']
        eta_to = Q(format_requant['to_eta'], 'to_eta')
        eta_from = Q(eq.SILICON_FORMAT_ETA_CAP[src])
        if not 0 < eta_to <= Q(eq.SILICON_FORMAT_ETA_CAP[dst]):
            raise ValueError('to_eta exceeds the sealed format cap')
        parts['byte_ratio'] = Q(eq.FORMAT_BPW[dst]) / Q(eq.FORMAT_BPW[src])
        parts['eta_ratio'] = eta_from / eta_to
        f *= parts['byte_ratio'] * parts['eta_ratio']
    return f, parts


def derive_delta_ms(hw, wl, buckets, f, grid_per_call=None):
    """Exact per-bucket deltas (ms). grid_per_call: {bucket: workgroups per launch} for the
    empty-workgroup charge of dropped slots (dynamic-k only)."""
    launch = Q(hw['launch_overhead']['aql_launch_us'])
    empty_ns = Q(hw['launch_overhead']['empty_wg_launch_ns'])
    rows = {}
    for name in buckets:
        b = wl['kernels'][name]
        total, calls = Q(b['total_ms']), I(b['calls'])
        fixed = calls * launch / 1000
        work = total - fixed
        if work <= 0:
            raise ValueError(f'{name}: bucket smaller than its launch floor')
        dropped = Fraction(0)
        if grid_per_call and name in grid_per_call:
            dropped = I(grid_per_call[name]) * calls
        new = fixed + work * f + dropped * empty_ns / 1_000_000
        rows[name] = dict(total_ms=total, calls=calls, fixed_ms=fixed, work_ms=work, new_ms=new,
                          delta_ms=new - total)
    return rows


def _quality_checks(checks, tier, ev):
    budget = eq.quality_tier(tier)
    checks.add('quality_tier_bounded', tier != 'lossless',
               f"tier {tier}: KL <= {budget['kl_max_nats']} nats, top-1 >= {budget['top1_min']}",
               'a bounded proof cannot claim the lossless tier')
    checks.add('quality_source', ev['source'] in eq.QUALITY_EVIDENCE_SOURCES,
               f"quality measured ({ev['source']}) against {ev['reference_arm']}",
               f"quality source {ev['source']!r} is not a measurement; proxies only rank ideas")
    checks.add('quality_tokens', ev['eval_tokens'] >= eq.QUALITY_MIN_EVAL_TOKENS,
               f"{ev['eval_tokens']} teacher-forced tokens >= {eq.QUALITY_MIN_EVAL_TOKENS}",
               f"{ev['eval_tokens']} tokens < {eq.QUALITY_MIN_EVAL_TOKENS} minimum")
    checks.le('quality_kl', Q(ev['kl_nats']), Q(budget['kl_max_nats']),
              f"KL {ev['kl_nats']} <= {budget['kl_max_nats']} nats ({tier})",
              f'KL exceeds the {tier} budget')
    checks.le('quality_top1', Q(budget['top1_min']), Q(ev['top1_agreement']),
              f"top-1 {ev['top1_agreement']} >= {budget['top1_min']} ({tier})",
              f'top-1 agreement below the {tier} floor')


def prove_bounded(hw, model, baseline, p):
    wl = get_workload(baseline, p['workload'])
    checks = Checks()
    step = Q(wl['step_ms'])
    bq = p['bounded_quality']
    tier = p['quality_tier']
    dk, fr = bq.get('dynamic_k'), bq.get('format_requant')
    _scope_check(checks, wl, p)
    _plan_vram_checks(checks, hw, model, p)
    kernel_metrics, limiting = _structural_kernel_checks(hw, wl, p, checks)
    _quality_checks(checks, tier, bq['evidence'])

    grid = None
    if dk is not None:
        k = Q(dk['k_eff_mean'])
        checks.add('dynk_source', dk['source'] in eq.DYNK_EVIDENCE_SOURCES,
                   f"E[k_eff] measured ({dk['source']}, {dk['tokens']} tokens)",
                   f"E[k_eff] source {dk['source']!r} is not a measurement")
        checks.add('dynk_tokens', dk['tokens'] >= eq.QUALITY_MIN_EVAL_TOKENS,
                   f"{dk['tokens']} routed tokens >= {eq.QUALITY_MIN_EVAL_TOKENS}",
                   f"{dk['tokens']} routed tokens < {eq.QUALITY_MIN_EVAL_TOKENS}")
        checks.add('dynk_k_range', I(dk['k_min']) <= k <= eq.DYNK_TOP_K,
                   f"k_min {dk['k_min']} <= E[k_eff] {float(k)} <= {eq.DYNK_TOP_K}",
                   f"E[k_eff] {float(k)} outside [k_min {dk['k_min']}, {eq.DYNK_TOP_K}]")
        checks.add('dynk_rows', all(Q(r.get('k_eff', -1)) == k for r in p['kernels']),
                   'every routed kernel row declares k_eff == E[k_eff]',
                   'kernel rows must declare k_eff equal to dynamic_k.k_eff_mean')
        # Dropped slots still launch their workgroups (they exit at once): charge them as empty.
        grid = {name: Fraction(row['grid']) * (1 - k / eq.DYNK_TOP_K)
                for name, row in zip(bq['routed_buckets'], p['kernels'])}
        grid = {name: int(g) for name, g in grid.items()}  # floor: whole workgroups
    if dk is None:
        checks.add('dynk_rows', not any('k_eff' in r for r in p['kernels']),
                   'no k_eff rows without dynamic_k', 'k_eff kernel rows require a dynamic_k block')
    if fr is not None:
        checks.add('requant_eta_source', fr['eta_source'] == 'silicon_bench',
                   f"target eta {fr['to_eta']} measured on silicon (bench_q2_streamer)",
                   'target eta is modeled; only a silicon bench may fund a format change')

    target_ms, picked, ok = _target_buckets(wl, bq['routed_buckets'], checks, 'routed')
    checks.add('routed_rows', len(bq['routed_buckets']) == len(p['kernels']),
               'one kernel row per routed bucket (same order)',
               'routed_buckets and kernel rows must pair 1:1')
    if not ok or len(bq['routed_buckets']) != len(p['kernels']):
        return _bounded(_result(checks, None), tier)
    f, parts = scale_factor(dk, fr)
    rows = derive_delta_ms(hw, wl, bq['routed_buckets'], f, grid)
    delta = sum((r['delta_ms'] for r in rows.values()), Fraction(0))
    checks.equal_num('bounded_derived_delta', delta, Q(bq['derived_delta_ms']),
                     f'derived routed delta {float(delta):.9f} ms (f = {float(f):.9f})',
                     'declared derived_delta_ms != exact derivation')
    checks.equal_num('bounded_step_delta', delta, Q(p['expected_step_ms_delta']),
                     f'step delta {float(delta):.9f} ms', 'expected_step_ms_delta != derivation')
    for (name, r), row in zip(rows.items(), p['kernels']):
        checks.equal_num(f'bounded_row_delta[{row["name"]}]', r['delta_ms'], Q(row['delta_ms']),
                         f"{row['name']} <- {name}: {float(r['total_ms']):.6f} -> {float(r['new_ms']):.6f} ms",
                         f"{row['name']}: kernel delta_ms != derived bucket delta")
    # Physical floor: the scaled routed bytes at the target format's sealed cap.
    m1 = model['active_bytes_per_step']['M1']['routed_active_per_gpu_bytes']
    routed = Q(m1) * (parts.get('k_ratio', 1)) * parts.get('byte_ratio', 1)
    fmt = fr['to_format'] if fr is not None else 't3'
    bw = Q(hw['min_gpu_hbm_bw_gbs']) * Q(eq.SILICON_FORMAT_ETA_CAP[fmt]) * 1000
    floor_ms = routed / bw / 1000
    new_total = sum((r['new_ms'] for r in rows.values()), Fraction(0))
    checks.le('bounded_physical_floor', floor_ms, new_total,
              f'routed buckets {float(new_total):.6f} ms >= HBM floor {float(floor_ms):.6f} ms',
              'scaled routed buckets fall below the HBM roofline floor')
    _queue_bound(checks, wl, I(p['expected_dispatch_delta']))
    checks.add('dispatch_claim', I(p['expected_dispatch_delta']) <= I(p['claims']['max_dispatch_delta']),
               'dispatch delta within claim', 'dispatch delta exceeds claim')
    accepted_base, accepted_new = _shared_acceptance(checks, wl, p)
    share = target_ms / step
    checks.le('amdahl_roi', Fraction(15, 100), share, f'routed share {float(share):.2%} >= 15%',
              f'routed share {float(share):.2%} < 15% ROI floor')
    extra = dict(kind='bounded_quality', quality_tier=tier, scale_factor=float(f),
                 scale_parts={k: float(v) for k, v in parts.items()},
                 routed_rows={n: {k: float(v) for k, v in r.items()} for n, r in rows.items()},
                 routed_floor_ms=float(floor_ms))
    metrics, rates = _finish_metrics(hw, wl, p, accepted_base, accepted_new, step, delta, target_ms,
                                     limiting, kernel_metrics, extra)
    if metrics is None:
        checks.add('step_positive', False, 'modeled step positive', 'modeled step <= 0')
        return _bounded(_result(checks, None), tier)
    _claim_checks(checks, p, metrics, *rates)
    return _bounded(_result(checks, metrics), tier)


def _bounded(result, tier):
    result['quality_tier'] = tier
    result['scoreboard'] = SCOREBOARD_BOUNDED
    return result


def scoreboard(proof):
    """Lossless proofs carry no quality fields (legacy results are unchanged)."""
    return proof.get('scoreboard', SCOREBOARD_LOSSLESS), proof.get('quality_tier', 'lossless')


def dense_shard_audit(hw, model, groups, tp=3, collective_us=eq.LL_COLLECTIVE_US, n_layers=None):
    """Per-site Iron Rule verdicts for sharding TP-replicated dense projections.

    groups: [{'site': str, 'patterns': [pattern names], 'per_layer_sites': int}] where the
    patterns' replicated bytes are summed from the sealed model spec. Every site needs its own
    LL all-gather because its outputs are consumed at a distinct dependency point."""
    pats = {}
    for row in model['patterns']:
        if row.get('tp_shard', 1) == 1 and not row.get('vision') and not row.get('drafter'):
            pats[row['pattern']] = pats.get(row['pattern'], 0) + row['bytes_total']
    n_layers = n_layers or model['architecture']['n_layer']
    out = []
    for g in groups:
        missing = [name for name in g['patterns'] if name not in pats]
        if missing:
            raise ValueError(f"{g['site']}: unknown pattern(s) {missing}")
        total = sum(pats[name] for name in g['patterns'])
        layers = g.get('layers', n_layers)
        per_layer = total / layers
        site = eq.dense_shard_site(hw, int(per_layer), tp, g.get('per_layer_sites', 1), collective_us)
        out.append(dict(site=g['site'], patterns=g['patterns'], layers=layers,
                        replicated_bytes_total=total, replicated_bytes_per_layer=per_layer,
                        saving_us_per_layer=site['saving_us'], collective_us_per_layer=site['collective_us'],
                        net_us_per_layer=site['net_us'], net_ms_per_token=site['net_us'] * layers / 1000,
                        break_even_bytes_per_layer=site['break_even_bytes'],
                        verdict='NET_POSITIVE' if site['net_positive'] else 'NET_NEGATIVE'))
    return out
