"""Offline gfx906 equations. Decimal GB/s; time in us unless explicitly ms."""
import math
from collections.abc import Mapping

from .schema import extract_kernels, get_workload

# gfx906 allocation units and host packet policy not exposed by profile v1.
VGPR_UNIT, SGPR_UNIT, LDS_UNIT = 4, 16, 512
MAX_WGS, MAX_THREADS, MAX_SGPR = 16, 1024, 102
AQL_PACKETS = 2048

# Empirically measured 3x MI50 (gfx906) silicon ceilings (2026-12-21):
# - G1 live silicon gate (catalogs/moonshot_g123_live_silicon_20261221.json):
#   T3 3-bit VALU unpack caps sustained HBM efficiency at 0.491581 (412.8 GB/s);
#   FP8 caps at 0.781833 (656.5 GB/s).
# - v5 1-launch Whole-FFN live silicon run (catalogs/moonshot_whole_ffn_v5_live_20261221.json):
#   30,324 B .text (185% of 16 KiB L1I) incurred ~1.07 ms across 40 launches (~31.5 us / L1I-multiple / launch).
SILICON_FORMAT_ETA_CAP = {
    't3': 0.491581,
    'fp8': 0.781833,
    'q4': 1.0,
    'q2': 0.965377,
}
L1I_OVERFLOW_US_PER_MULTIPLE_PER_LAUNCH = 31.5

# Rung 1/2 (opus_rung12): weight-format storage cost in bits per weight (row scales included at
# K=5120). Derived, never declared by a proposal.
FORMAT_BPW = {'t3': 3.0, 'q2': 2.25, 'fp8': 8.0, 'q4': 4.5}

# Bounded-quality tiers (MOONSHOT_ULTRA_BUILD §6.3). 'lossless' is the bit-exact scoreboard. The
# other tiers form a separate, opt-in scoreboard. A bounded proof never funds a lossless claim, and
# its budget is model-level, measured against the lossless reference arm (teacher-forced KL, top-1).
QUALITY_TIERS = {
    'lossless': {'kl_max_nats': 0.0, 'top1_min': 1.0, 'rank': 0},
    'q1_kl_001': {'kl_max_nats': 0.010, 'top1_min': 0.985, 'rank': 1},
    'q2_kl_002': {'kl_max_nats': 0.020, 'top1_min': 0.975, 'rank': 2},
    'q4_kl_0035': {'kl_max_nats': 0.035, 'top1_min': 0.96, 'rank': 3},
}
QUALITY_MIN_EVAL_TOKENS = 4096
QUALITY_EVIDENCE_SOURCES = ('live_teacher_forced', 'offline_teacher_forced')

# Dynamic-k routed-expert pruning: router top-k of the model and the accepted E[k_eff] sources.
DYNK_TOP_K = 6
DYNK_EVIDENCE_SOURCES = ('live_counter', 'router_trace')

# G3 live LL-BAR0 all-gather at M=1 (catalogs/moonshot_g123_live_silicon_20261221.json, g3_ll_m1_us).
LL_COLLECTIVE_US = 12.80


def quality_tier(name):
    """Budget of a quality tier; unknown names are an error, never a silent lossless."""
    if name not in QUALITY_TIERS:
        raise ValueError(f'unknown quality_tier: {name!r}')
    return QUALITY_TIERS[name]


def quality_admits(name, kl_nats, top1):
    tier = quality_tier(name)
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
               for x in (kl_nats, top1)) or kl_nats < 0 or not 0 <= top1 <= 1:
        raise ValueError('invalid quality evidence')
    return kl_nats <= tier['kl_max_nats'] and top1 >= tier['top1_min']


def dynk_routed_bytes(hbm_bytes_routed, k_eff, top_k=DYNK_TOP_K):
    """Routed-expert HBM bytes at mean k_eff live slots: hbm_bytes_routed * (k_eff / top_k).

    Dropped slots read no gate/up/down tile (their workgroups exit before any HBM load), so routed
    traffic is linear in the number of live slots. Shared-expert and dense bytes do not scale."""
    _counts(hbm_bytes_routed, top_k)
    if (isinstance(k_eff, bool) or not isinstance(k_eff, (int, float)) or not math.isfinite(k_eff)
            or not 0 < k_eff <= top_k or not top_k):
        raise ValueError(f'k_eff must be in (0, {top_k}]')
    return hbm_bytes_routed * k_eff / top_k


def dense_shard_site(hw, replicated_bytes, tp=3, sites=1, collective_us=LL_COLLECTIVE_US, eta=1.0):
    """Lossless TP sharding of TP-replicated dense projections at one dependency site.

    Each rank streams 1/tp of the rows (bit-identical outputs) and one LL all-gather per site and
    layer re-assembles them. The HBM saving is an upper bound (eta=1.0 credits full roofline speed);
    the collective cost is the live G3 latency. net_us > 0 is required for a positive proof."""
    _counts(replicated_bytes, tp, sites)
    if tp < 2 or not 0 < eta <= 1 or collective_us < 0:
        raise ValueError('invalid sharding geometry')
    bw = hw['min_gpu_hbm_bw_gbs'] * eta * 1000  # bytes per us
    saved = replicated_bytes * (tp - 1) / tp
    saving_us = saved / bw
    cost_us = sites * collective_us
    return dict(replicated_bytes=replicated_bytes, saved_bytes=saved, saving_us=saving_us,
                collective_us=cost_us, net_us=saving_us - cost_us,
                break_even_bytes=cost_us * bw * tp / (tp - 1), net_positive=saving_us > cost_us)


def format_eta_cap(kernel_spec):
    """Return live-measured VALU-unpack HBM efficiency ceiling for a weight format."""
    fmt = kernel_spec.get('weight_format')
    if fmt is not None:
        key = str(fmt).strip().lower()
        if key not in SILICON_FORMAT_ETA_CAP:
            raise ValueError(f'unknown weight_format: {fmt}')
        return SILICON_FORMAT_ETA_CAP[key]
    name = str(kernel_spec.get('name', '')).lower()
    if any(tok in name for tok in ('_t3_', 'fitq_t3', 'whole_ffn', 'down_h128')):
        return SILICON_FORMAT_ETA_CAP['t3']
    if 'fp8' in name or 'e4m3' in name:
        return SILICON_FORMAT_ETA_CAP['fp8']
    return 1.0


def l1i_overflow_us(hw, text_bytes, launches):
    """Continuous L1I instruction-cache refill penalty when .text > l1i_bytes_per_cu (16 KiB)."""
    _counts(text_bytes, launches)
    l1i = hw['isa_constants']['l1i_bytes_per_cu']
    if text_bytes <= l1i or launches == 0:
        return 0.0
    return launches * ((text_bytes - l1i) / l1i) * L1I_OVERFLOW_US_PER_MULTIPLE_PER_LAUNCH


def _counts(*values):
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError('expected nonnegative integer counts')


def hbm_efficiency(hw, waves_per_cu):
    """Interpolate measured bins for partial SIMD residency, saturating at the last bin."""
    waves = waves_per_cu / hw['isa_constants']['simd_per_cu']
    if not math.isfinite(waves) or waves < 0:
        raise ValueError('invalid waves')
    x, y = 0, 0
    for point in hw['hbm_efficiency_vs_waves_per_simd']['points']:
        end, eff = point['waves_per_simd'], point['efficiency']
        if waves <= end:
            return y + (eff-y)*(waves-x)/(end-x)
        x, y = end, eff
    return y


def calc_occupancy(hw, vgpr, sgpr, lds_bytes, threads_per_wg):
    _counts(vgpr, sgpr, lds_bytes, threads_per_wg)
    isa = hw['isa_constants']
    simds, wave = isa['simd_per_cu'], isa['wavefront_size']
    w = (threads_per_wg + wave - 1) // wave
    v = (vgpr + VGPR_UNIT-1) // VGPR_UNIT * VGPR_UNIT
    s = (sgpr + SGPR_UNIT-1) // SGPR_UNIT * SGPR_UNIT
    l = (lds_bytes + LDS_UNIT-1) // LDS_UNIT * LDS_UNIT
    tier = next((b['waves_per_simd'] for b in hw['vgpr_occupancy_table']
                 if b['vgpr_min'] <= v <= b['vgpr_max']), 0)
    limits = {
        'vgpr': simds * min(tier, isa['vgpr_per_simd']//v) if v else 0,
        'sgpr': simds * (isa['sgpr_per_simd']//s) if 0 < sgpr <= MAX_SGPR else 0,
        'lds': (isa['lds_bytes_per_cu']//l if l else MAX_WGS)*w,
        'threads': MAX_WGS*w if threads_per_wg <= MAX_THREADS else 0,
    }
    groups = min(limits.values())//w if w else 0
    active = groups*w
    return dict(active_waves_per_simd=active/simds, active_waves_per_cu=active,
                active_wgs_per_cu=groups, waves_per_wg=w, vgpr_alloc=v, sgpr_alloc=s,
                lds_alloc_bytes=l, limiting_factor=min(limits, key=limits.get),
                hbm_efficiency=hbm_efficiency(hw, active), limits=limits)


def bar0_us(hw, payload, syncs):
    _counts(payload, syncs)
    link = hw['pcie_bar0']
    return payload/(link['unidirectional_gbs']*1000) + syncs*link['sync_overhead_us_per_allreduce']


def empty_wg_us(hw, count):
    _counts(count)
    return count*hw['launch_overhead']['empty_wg_launch_ns']/1000


def launch_us(hw, count):
    _counts(count)
    return count*hw['launch_overhead']['aql_launch_us']


def calc_kernel_time_us(hw, kernel_spec):
    """Roofline + serialized wire, dispatch and empty groups. No user BW overrides."""
    k = kernel_spec
    efficiency = 1.0
    if any(key in k for key in ('vgpr', 'sgpr', 'lds_bytes', 'block_size')):
        occ = calc_occupancy(hw, k['vgpr'], k['sgpr'], k['lds_bytes'] + k['dynamic_lds_bytes'], k['block_size'])
        efficiency = occ['hbm_efficiency']
        if not efficiency:
            raise ValueError('zero residency')
    fmt_cap = format_eta_cap(k)
    eff_final = min(efficiency, fmt_cap)
    bw = hw['min_gpu_hbm_bw_gbs'] * eff_final
    peaks = hw['compute_peaks_per_gpu']
    launches = k.get('dispatches', k.get('launches', 1))
    empty = (k['grid']-k['active_wgs'])*launches if 'grid' in k else k.get('empty_wgs', 0)
    text_bytes = k.get('text_bytes', 0)
    _counts(*(k.get(key, 0) for key in ('hbm_bytes', 'ops_dp4a', 'flops_fp16', 'flops_fp32')))
    # Dynamic-k routed kernels: a dropped slot's workgroups read and compute nothing.
    k_eff = k.get('k_eff')
    live = 1.0 if k_eff is None else dynk_routed_bytes(1, k_eff)
    times = {
        'HBM': k.get('hbm_bytes', 0)*live/(bw*1000),
        'VALU': live*(k.get('ops_dp4a', 0)/peaks['dp4a_int8_tops'] +
                      k.get('flops_fp16', 0)/peaks['fp16_tflops'] +
                      k.get('flops_fp32', 0)/peaks['fp32_tflops']) / 1e6,
        'BAR0': bar0_us(hw, k.get('bar0_bytes', 0), k.get('bar0_syncs', 0)),
        'LAUNCH': launch_us(hw, launches), 'EMPTY_WG': empty_wg_us(hw, empty),
        'L1I': l1i_overflow_us(hw, text_bytes, launches),
    }
    total = max(times['HBM'], times['VALU']) + times['BAR0'] + times['LAUNCH'] + times['EMPTY_WG'] + times['L1I']
    extra = {} if k_eff is None else {'k_eff': k_eff, 'hbm_bytes_effective': k.get('hbm_bytes', 0)*live}
    return {**{f't_{key.lower()}_us': v for key, v in times.items()}, 'total_us': total, **extra,
            'hbm_efficiency': eff_final, 'occupancy_hbm_efficiency': efficiency,
            'format_eta_cap': fmt_cap, 'effective_hbm_bw_gbs': bw,
            'limiting_bound': max(times, key=times.get)}


def calc_step_and_tok_s(hw, model, baseline, workload, kernel_deltas=None, accepted_tokens=None,
                        draft_ms_delta=0.0, host_ms_delta=0.0):
    """Only sealed, disjoint workload rows fund latency reductions. Never clamp."""
    wl = get_workload(baseline, workload)
    step, accepted = wl['step_ms'], wl['accepted_tokens']
    tokens = accepted if accepted_tokens is None else accepted_tokens
    deltas = {} if kernel_deltas is None else kernel_deltas
    if isinstance(deltas, Mapping):
        deltas = [{'name': name, 'delta_ms': dt} for name, dt in deltas.items()]
    costs, changes = {}, []
    for row in deltas:
        name = row['name']
        if set(row) != {'name', 'delta_ms'} or name in costs or name not in wl['kernels']:
            raise ValueError(f'unknown, duplicate or unbound bucket {name}')
        cost = wl['kernels'][name]['total_ms']
        dt = row['delta_ms']
        if cost <= 0 or cost+dt <= 0 or not math.isfinite(cost+dt):
            raise ValueError(f'nonpositive or invalid bucket: {name}')
        costs[name] = cost
        changes.append(dt)
    if draft_ms_delta or host_ms_delta:
        raise ValueError('unbound host/draft deltas')
    # Unchanged companion rows must not inflate ROI or the elimination ceiling.
    targets = [name for name, dt in zip(costs, changes) if dt < 0]
    budget, dt = math.fsum(costs[name] for name in targets), math.fsum(changes)
    new, floor = step+dt, step-budget
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
           for v in (accepted, tokens, step, new, floor)):
        raise ValueError('invalid step, residual or acceptance')
    before, after = accepted*1000/step, tokens*1000/new
    ceiling = tokens*1000/floor
    if not all(math.isfinite(x) for x in (before, after, ceiling, after/before)):
        raise ValueError('nonfinite throughput')
    return dict(workload=workload, baseline_step_ms=step, proposed_step_ms=new, delta_ms=dt,
                baseline_tok_s=before, proposed_tok_s=after, speedup_x=after/before,
                amdahl_ceiling_tok_s=ceiling, target_kernels=targets,
                target_baseline_ms=budget, accepted_tokens=tokens)


def rank_budget(hw, plan, rank, m, stride, extra=0, outside=0):
    """Replay W37 high-water accounting. RX is preallocated; check, don't add twice."""
    _counts(m, stride, extra, outside)
    if not m or not stride:
        raise ValueError('positive width and stride required')
    gpu = hw['gpus'][rank['rank']]
    if 'arena' in plan:  # an engine that allocates everything before the first step, for every probed width
        limit = min(rank['cap'], gpu['vram_ceiling_bytes'], hw['isa_constants']['vram_ceiling_bytes_per_gpu'])
        used = max(plan['arena']['bytes'], rank['used']) + rank['reserve'] + extra + outside
        return dict(rank=rank['rank'], resident=plan['arena']['bytes'], reserve=rank['reserve'], extra=extra, limit=limit,
                    total_bytes=used, margin=limit-used, fits=used <= limit)
    limit = min(rank['cap'], gpu['vram_ceiling_bytes'], hw['isa_constants']['vram_ceiling_bytes_per_gpu'],
                hw['topology']['live_sysfs_vram_total_bytes_per_gpu'] - rank['outside_bytes'] - outside)
    values = m*stride + plan['score_scratch']
    moe = plan['moe_per_row']*m + plan['moe_fixed']
    state = plan['state_per_row']*m + plan['state_fixed']
    tokens = plan['token_per_row']*m
    rx = plan['rx_per_row']*m
    added = values + moe + state + tokens + plan['descriptors'] + extra
    used = rank['used'] + added + rank['reserve']
    margin = limit-used
    max_stride = stride + min(margin, plan['values_cap']-values)//m
    return dict(rank=rank['rank'], resident=rank['used'], reserve=rank['reserve'], values=values,
                moe_scratch=moe, state=state, tokens=tokens, descriptors=plan['descriptors'],
                extra=added, limit=limit, total_bytes=used, margin=margin, max_stride=max_stride,
                rx=rx, rx_capacity=rank['rx_capacity'],
                fits=stride <= max_stride and rx <= rank['rx_capacity'])


def calc_vram_admission(hw, model, M, row_bytes, extra_bytes=0):
    plan = model['resident_ledger']
    if (plan['spec_id'] != model['spec_id'] or plan['hw_id'] != hw['spec_id'] or
            [r['rank'] for r in plan['ranks']] != list(range(hw['topology']['tp']))):
        raise ValueError('missing or inconsistent resident ranks')
    ranks = [rank_budget(hw, plan, r, M, row_bytes, extra_bytes) for r in plan['ranks']]
    worst = min(ranks, key=lambda x: x['margin'])
    return dict(ranks=ranks, margins=[r['margin'] for r in ranks], cap_bytes=worst['limit'],
                headroom_bytes=worst['margin'], total_bytes=worst['total_bytes'],
                fits=all(r['fits'] for r in ranks))


def rank_bottlenecks(baseline, workload, min_pct=15.0):
    wl = get_workload(baseline, workload)
    step, accepted = wl['step_ms'], wl['accepted_tokens']
    ranked = []
    for k in extract_kernels(wl):
        ms = k['ms']
        if not 0 < ms < step:
            raise ValueError('invalid bucket size')
        pct = ms*100/step
        if pct >= min_pct:
            ranked.append(dict(name=k['name'], ms=ms, us=k['us'], pct_of_step=pct,
                               max_tok_s_if_2x=accepted*1000/(step-ms/2),
                               max_tok_s_if_eliminated=accepted*1000/(step-ms),
                               gain_pct_if_2x=100*ms/(2*step-ms),
                               gain_pct_if_eliminated=100*ms/(step-ms)))
    return sorted(ranked, key=lambda row: row['ms'], reverse=True)
