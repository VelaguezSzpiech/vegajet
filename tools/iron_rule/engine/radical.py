"""Radical Iron Rule proof extensions (whole-layer fusion, async BAR0, phrase-MTP).

All inequalities and derivations use exact rational arithmetic over the decimal JSON
values of the locked specs.  This module is strictly offline (CPU + stdlib only) and
never edits or bypasses a sealed spec.
"""
from fractions import Fraction
import math

from . import equations as eq
from .schema import get_workload

KIND_FUSION = 'fusion_chain'
KIND_ASYNC = 'async_bar0_overlap'
KIND_PHRASE = 'phrase_mtp'
KIND_KERNEL = 'kernel_delta'
RADICAL_KINDS = (KIND_FUSION, KIND_ASYNC, KIND_PHRASE)
MAX_EPOCH = 1 << 29
MAX_PHRASE_BUDGET = 64


def Q(value, what='value'):
    """Exact rational from an int/float/decimal string (rejects bool/non-finite)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{what}: expected a number, got {value!r}')
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f'{what}: non-finite number')
        return Fraction(repr(value))
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f'{what}: not a number: {value!r}') from exc
    raise ValueError(f'{what}: expected a number, got {type(value).__name__}')


def I(value, what='value'):
    v = Q(value, what)
    if v.denominator != 1:
        raise ValueError(f'{what}: expected an integer, got {value!r}')
    return v


def Fnum(value):
    """JSON-safe representation of a Fraction."""
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return int(value)
        return float(value)
    return value


def same(a, b, rel=1e-9, abs_=0):
    a, b = Q(a), Q(b)
    return abs(a - b) <= max(Q(abs_), Q(rel) * max(abs(a), abs(b)))


class Checks:
    """Ordered proof-check ledger with human-readable disproof reasons."""

    def __init__(self):
        self.items = []

    def add(self, name, passed, reason_ok, reason_fail=None, **extra):
        ok = bool(passed)
        item = {'name': name, 'passed': ok, 'reason': reason_ok if ok else (reason_fail or reason_ok)}
        item.update(extra)
        self.items.append(item)
        return ok

    def equal_num(self, name, derived, declared, reason_ok, reason_fail, rel=1e-9):
        ok = same(derived, declared, rel)
        detail = (reason_ok if ok else
                  f'{reason_fail} (derived={float(derived):.12g}, declared={float(declared):.12g})')
        return self.add(name, ok, detail, readout={'derived': Fnum(derived), 'declared': Fnum(declared)})

    def le(self, name, lhs, rhs, reason_ok, reason_fail):
        ok = Q(lhs) <= Q(rhs)
        detail = (reason_ok if ok else
                  f'{reason_fail} ({float(lhs):.12g} > {float(rhs):.12g})')
        return self.add(name, ok, detail, readout={'lhs': Fnum(lhs), 'rhs': Fnum(rhs)})


def _fail_metrics():
    return dict.fromkeys((
        'baseline_step_ms', 'proposed_step_ms', 'baseline_tok_s', 'proposed_tok_s',
        'gain_pct', 'amdahl_max_tok_s', 'limiting_bound', 'speedup_x', 'delta_ms',
        'accepted_tokens', 'baseline_accepted_tokens', 'target_baseline_ms', 'kernels'))


def _result(checks, metrics):
    failed = [c for c in checks.items if not c['passed']]
    return dict(verdict='DISPROVED' if failed else 'PROVED',
                proof_checks=checks.items,
                disproof_reasons=[c['reason'] for c in failed],
                metrics=metrics or _fail_metrics())


def _scope_check(checks, wl, p):
    expected = wl.get('scope', 'token' if 'prompt_tokens' in wl else 'step')
    checks.add('scope', p['scope'] == expected,
               f"{p['workload']}: {p['scope']} units match the sealed workload",
               f"scope {p['scope']!r} != sealed workload scope {expected!r}")


def _plan_vram_checks(checks, hw, model, p):
    """Resident-arena admission and probed-width checks shared by all radical kinds."""
    plan = model['resident_ledger']
    m = p.get('M', plan['min_m'])
    stride = p.get('row_bytes', plan['row_bytes'])
    checks.add('resident_plan', m in plan['probed_widths'] and stride >= plan['row_bytes'],
               f"{plan.get('widths_note', 'W37 calibrated widths')} {plan['probed_widths']}, minimum stride {plan['row_bytes']} B",
               f"width {m} must be in {plan['probed_widths']} and stride {stride} >= {plan['row_bytes']}")
    memory = eq.calc_vram_admission(hw, model, m, stride, p.get('extra_vram_bytes', 0))
    checks.add('vram_bound', memory['fits'],
               f"all ranks incl RX/values; byte margins {memory['margins']}",
               f"VRAM admission failed; margins {memory['margins']}")
    return memory, m, stride


def _structural_kernel_checks(hw, wl, p, checks):
    """gfx906 resource, occupancy, L1I, ABI and launch-geometry checks per declared kernel."""
    isa = hw['isa_constants']
    kernel_metrics = {}
    timings = []
    for row in p['kernels']:
        name = row['name']
        lds = row['lds_bytes'] + row['dynamic_lds_bytes']
        occ = eq.calc_occupancy(hw, row['vgpr'], row['sgpr'], lds, row['block_size'])
        detail = kernel_metrics[name] = {'occupancy': occ}
        checks.add(f'register_bound[{name}]',
                   row['vgpr'] <= isa['vgpr_per_simd'] and row['sgpr'] <= eq.MAX_SGPR,
                   f"VGPR={row['vgpr']}, SGPR={row['sgpr']} fit gfx906 register files",
                   f"{name}: VGPR={row['vgpr']}, SGPR={row['sgpr']} exceed gfx906 limits")
        checks.add(f'lds_bound[{name}]',
                   occ['lds_alloc_bytes'] <= isa['lds_bytes_per_cu'],
                   f"allocated LDS {occ['lds_alloc_bytes']} B <= {isa['lds_bytes_per_cu']} B",
                   f"{name}: allocated LDS {occ['lds_alloc_bytes']} B > {isa['lds_bytes_per_cu']} B")
        checks.add(f'occupancy_bound[{name}]', occ['active_waves_per_cu'] >= 16,
                   f"whole-WG residency {occ['active_waves_per_cu']} >= 16 waves/CU",
                   f"{name}: residency {occ['active_waves_per_cu']} < 16 waves/CU")
        checks.add(f'l1i_bound[{name}]',
                   row['text_bytes'] <= min(16384, isa['l1i_bytes_per_cu']),
                   f"section {row['text_bytes']} <= 16384 B L1I safe limit",
                   f"{name}: .text {row['text_bytes']} > 16384 B L1I cliff")
        for field in ('vgpr_spill_count', 'sgpr_spill_count',
                      'private_segment_fixed_size', 'uses_dynamic_stack'):
            checks.add(f'{field}[{name}]', not row[field],
                       f"{name}: {field}=0/false",
                       f"{name}: {field}={row[field]} must be zero/false")
        grid, active, block = row['grid'], row['active_wgs'], row['block_size']
        checks.add(f'launch_geometry[{name}]',
                   block <= eq.MAX_THREADS and grid * block < 2**32,
                   f"{grid} groups x {block} threads fit AQL",
                   f"{name}: invalid launch geometry {grid}x{block}")
        checks.add(f'empty_wg_bound[{name}]',
                   0 <= (grid - active) * 100 <= 15 * grid,
                   f"{grid-active}/{grid} empty groups <= 15%",
                   f"{name}: {(grid-active)*100/grid if grid else 0:.2f}% empty groups > 15%")
        bucket = wl['kernels'].get(name)
        binding = bucket.get('plan') if bucket else None
        if binding is not None:
            checks.add(f'plan[{name}]',
                       all(binding[k] == row[k] for k in
                           ('grid', 'active_wgs', 'block_size', 'dispatches')),
                       f"{name}: absolute launch geometry matches sealed plan",
                       f"{name}: launch geometry differs from sealed plan")
            checks.add(f'abi[{name}]', row['abi'] == binding['abi'],
                       f"{name}: kernarg/hidden-X ABI matches sealed plan",
                       f"{name}: ABI {row['abi']} != sealed {binding['abi']}")
            checks.add(f'work_floor[{name}]',
                       row['hbm_bytes'] >= binding['min_hbm_bytes'] and
                       row['ops_dp4a'] >= binding['min_ops_dp4a'],
                       f"{name}: retains modeled weight/operation demand",
                       f"{name}: drops below sealed work floor")
        if occ['active_wgs_per_cu'] and grid >= active:
            timing = eq.calc_kernel_time_us(hw, row)
            timings.append(timing)
            detail['timing_us'] = timing
    limiting = max(timings, key=lambda t: t['total_us'])['limiting_bound'] if timings else None
    return kernel_metrics, limiting


def _target_buckets(wl, names, checks, tag):
    picked, missing, duplicate = {}, [], []
    for name in names:
        if name in picked:
            duplicate.append(name)
            continue
        if name not in wl['kernels']:
            missing.append(name)
            continue
        picked[name] = wl['kernels'][name]
    ok = bool(picked) and not missing and not duplicate
    checks.add(f'{tag}_measured', ok,
               f"all {len(picked)} target bucket(s) exist in the sealed workload",
               f"{tag}: missing={missing}, duplicate={duplicate}")
    total = sum((Q(row['total_ms']) for row in picked.values()), Fraction(0))
    return total, picked, ok


def _claim_checks(checks, p, metrics, base_rate, new_rate, speedup, ceiling):
    claims = p['claims']
    checks.add('claim_speedup', speedup >= Q(claims['min_speedup']),
               f"speedup {float(speedup):.6f}x >= claimed min_speedup {claims['min_speedup']}",
               f"speedup {float(speedup):.6f}x < claimed min_speedup {claims['min_speedup']}")
    checks.add('net_speedup_bound', new_rate > base_rate,
               f"{float(base_rate):.6f} -> {float(new_rate):.6f} tok/s net gain is positive",
               f"no net throughput gain: {float(base_rate):.6f} -> {float(new_rate):.6f} tok/s")
    if 'target_tok_s' in p:
        target = Q(p['target_tok_s'])
        checks.add('target_supported', new_rate >= target,
                   f"proposed {float(new_rate):.6f} tok/s >= target {float(target):.6f}",
                   f"proposed {float(new_rate):.6f} tok/s < target {float(target):.6f}")
        if ceiling is not None:
            checks.add('target_within_amdahl', target <= ceiling,
                       f"target {float(target):.6f} <= Amdahl ceiling {float(ceiling):.6f} tok/s",
                       f"target {float(target):.6f} exceeds Amdahl ceiling {float(ceiling):.6f} tok/s")
    if ceiling is not None:
        checks.add('proposed_within_amdahl', new_rate <= ceiling,
                   f"modeled {float(new_rate):.6f} <= Amdahl ceiling {float(ceiling):.6f} tok/s",
                   f"modeled {float(new_rate):.6f} exceeds Amdahl ceiling {float(ceiling):.6f} tok/s")


def _finish_metrics(hw, wl, p, accepted_base, accepted_new, step, delta_ms, target_ms,
                    limiting_bound, kernel_metrics, extra=None):
    step_new = step + delta_ms
    floor = step - target_ms
    if step_new <= 0:
        return None, None
    base_rate = accepted_base * 1000 / step
    new_rate = accepted_new * 1000 / step_new
    speedup = new_rate / base_rate
    ceiling = accepted_new * 1000 / floor if floor > 0 else None
    metrics = dict(
        workload=p['workload'], arm=wl.get('arm', p['workload']),
        baseline_step_ms=float(step), proposed_step_ms=float(step_new),
        baseline_tok_s=float(base_rate), proposed_tok_s=float(new_rate),
        gain_pct=float((speedup - 1) * 100), speedup_x=float(speedup),
        amdahl_max_tok_s=None if ceiling is None else float(ceiling),
        limiting_bound=limiting_bound,
        accepted_tokens=float(accepted_new), baseline_accepted_tokens=float(accepted_base),
        target_baseline_ms=float(target_ms), delta_ms=float(delta_ms),
        kernels=kernel_metrics)
    if extra:
        metrics.update(extra)
    return metrics, (base_rate, new_rate, speedup, ceiling)


def _queue_bound(checks, wl, dispatch_delta, extra_packets=0):
    if 'launches' not in wl or 'fences' not in wl:
        checks.add('queue_bound', False, 'sealed step packet budget present',
                   'workload lacks sealed launches/fences packet budget')
        return
    packets = I(wl['launches']) + I(dispatch_delta) + I(extra_packets) + I(wl['fences'])
    checks.add('queue_bound', 0 < packets < eq.AQL_PACKETS,
               f"{wl['launches']} + ({int(dispatch_delta)}) + {int(extra_packets)} + "
               f"{wl['fences']} fences = {int(packets)} < {eq.AQL_PACKETS}",
               f"step requires {int(packets)} AQL packets including {wl['fences']} fences "
               f"(limit {eq.AQL_PACKETS})")


def _shared_acceptance(checks, wl, p, allow_increase=False):
    base = Q(wl['accepted_tokens'])
    new = Q(p['expected_accepted'])
    if allow_increase:
        checks.add('acceptance_positive', new > 0,
                   f"expected_accepted={float(new):.6f} > 0",
                   f"expected_accepted={float(new):.6f} must be > 0")
    else:
        checks.add('acceptance', new <= base,
                   f"acceptance {float(new):.6f} <= observed {float(base):.6f}; no unpriced increase",
                   f"acceptance {float(new):.6f} > observed {float(base):.6f} without phrase model")
    return base, new


# --------------------------------------------------------------------------------------------
# 1. Whole-layer fusion chain
# --------------------------------------------------------------------------------------------
def prove_fusion_chain(hw, model, baseline, p):
    wl = get_workload(baseline, p['workload'])
    checks = Checks()
    step = Q(wl['step_ms'])
    _scope_check(checks, wl, p)
    _plan_vram_checks(checks, hw, model, p)
    kernel_metrics, limiting = _structural_kernel_checks(hw, wl, p, checks)
    row = p['kernels'][0]
    name = row['name']
    occ = kernel_metrics[name]['occupancy']
    fc = p['fusion_chain']

    members = fc['member_resources']
    member_calls = sum((I(m['calls_per_step']) for m in members), Fraction(0))
    union_vgpr = sum((I(m['vgpr']) for m in members), Fraction(0))
    union_lds = sum((I(m['lds_bytes']) + I(m['dynamic_lds_bytes']) for m in members), Fraction(0))
    union_text = sum((I(m['text_bytes']) for m in members), Fraction(0))

    checks.add('fusion_union_vgpr', I(row['vgpr']) <= union_vgpr,
               f"fused VGPR {row['vgpr']} <= union bound {int(union_vgpr)}",
               f"fused VGPR {row['vgpr']} exceeds member union {int(union_vgpr)}")
    stream_cap = max(int(b['vgpr_max']) for b in hw['vgpr_occupancy_table']
                     if int(b['waves_per_simd']) >= 5)
    checks.add('fusion_stream_tier', I(row['vgpr']) <= stream_cap,
               f"fused VGPR {row['vgpr']} <= {stream_cap} (>=5 waves/SIMD tier)",
               f"fused VGPR {row['vgpr']} > {stream_cap} drops below 5 waves/SIMD")
    checks.add('fusion_union_lds',
               I(row['lds_bytes']) + I(row['dynamic_lds_bytes']) <= union_lds,
               f"fused LDS {int(row['lds_bytes'])+int(row['dynamic_lds_bytes'])} <= union {int(union_lds)}",
               f"fused LDS exceeds member union {int(union_lds)}")
    checks.add('fusion_union_text', I(row['text_bytes']) <= union_text,
               f"fused .text {row['text_bytes']} <= union {int(union_text)} B",
               f"fused .text {row['text_bytes']} exceeds union {int(union_text)} B")

    fused_calls = I(row['dispatches'])
    derived_launches = member_calls - fused_calls
    checks.add('fusion_launch_elimination',
               derived_launches >= 1 and derived_launches == I(fc['eliminated_launches']),
               f"member calls {int(member_calls)} - fused calls {int(fused_calls)} = "
               f"{int(derived_launches)} eliminated launches/step",
               f"derived eliminated launches {int(derived_launches)} != declared "
               f"{fc['eliminated_launches']}")

    derived_bytes = Fraction(0)
    for item in fc['intermediates']:
        volume = Fraction(1)
        for dim in item['shape']:
            volume *= I(dim)
        copies = I(item.get('copies', 2))
        calls = I(item.get('calls_per_step', 1))
        derived_bytes += volume * I(item['dtype_bytes']) * copies * calls
    checks.add('fusion_hbm_roundtrip',
               derived_bytes > 0 and derived_bytes == I(fc['eliminated_hbm_bytes']),
               f"intermediates sum = {int(derived_bytes)} B eliminated HBM2 roundtrip",
               f"derived eliminated HBM2 roundtrip {int(derived_bytes)} B != declared "
               f"{fc['eliminated_hbm_bytes']} B")

    min_bw = Q(hw['min_gpu_hbm_bw_gbs'])
    eff = Q(occ['hbm_efficiency'])
    derived_roundtrip_us = derived_bytes / (min_bw * eff * 1000)
    checks.equal_num('fusion_roundtrip_us', derived_roundtrip_us, Q(fc['roundtrip_us']),
                     f"roundtrip_us = bytes/(min_bw*eff*1000) = {float(derived_roundtrip_us):.6f} us",
                     'declared roundtrip_us does not match HBM2 physics')
    launch_us = Q(hw['launch_overhead']['aql_launch_us'])
    derived_aql_us = (I(fc['eliminated_launches']) + I(fc['eliminated_barriers'])) * launch_us
    checks.equal_num('fusion_aql_elimination', derived_aql_us, Q(fc['eliminated_aql_us']),
                     f"eliminated_aql_us = launches+barriers * {float(launch_us):.3f} us "
                     f"= {float(derived_aql_us):.6f} us",
                     'declared eliminated_aql_us does not match AQL launch physics')
    saving_ms = (derived_roundtrip_us + derived_aql_us) / 1000
    delta_ms = -saving_ms
    checks.equal_num('fusion_kernel_delta', Q(row['delta_ms']), delta_ms,
                     f"fused kernel delta = -{float(saving_ms):.9f} ms",
                     'kernel row delta_ms != derived eliminated HBM2 + AQL time')
    checks.equal_num('fusion_step_delta', Q(p['expected_step_ms_delta']), delta_ms,
                     f"step delta = -{float(saving_ms):.9f} ms",
                     'expected_step_ms_delta != derived eliminated HBM2 + AQL time')

    target_ms, _, _ = _target_buckets(wl, fc['source_buckets'], checks, 'fusion_target')
    checks.le('fusion_saving_within_target', saving_ms, target_ms,
              f"saving {float(saving_ms):.6f} ms <= target buckets {float(target_ms):.6f} ms",
              'fusion saving exceeds the measured source-bucket time')
    expected_dd = I(p['expected_dispatch_delta'])
    checks.add('fusion_dispatch_delta', expected_dd == -derived_launches,
               f"dispatch delta {int(expected_dd)} = -{int(derived_launches)} eliminated launches",
               f"dispatch delta {int(expected_dd)} != -{int(derived_launches)}")
    checks.add('dispatch_claim', expected_dd <= I(p['claims']['max_dispatch_delta']),
               f"dispatch delta {int(expected_dd)} <= {p['claims']['max_dispatch_delta']}",
               f"dispatch delta {int(expected_dd)} > {p['claims']['max_dispatch_delta']}")
    _queue_bound(checks, wl, expected_dd)
    accepted_base, accepted_new = _shared_acceptance(checks, wl, p)
    share = target_ms / step
    checks.le('amdahl_roi', Fraction(15, 100), share,
              f"target share {float(share):.2%} >= 15%",
              f"target share {float(share):.2%} < 15% ROI floor")

    extra = dict(kind=KIND_FUSION, eliminated_hbm_bytes=int(derived_bytes),
                 eliminated_launches=int(derived_launches),
                 eliminated_barriers=int(fc['eliminated_barriers']),
                 roundtrip_us=float(derived_roundtrip_us),
                 eliminated_aql_us=float(derived_aql_us),
                 member_calls=int(member_calls), fused_calls=int(fused_calls),
                 union_bounds=dict(vgpr=int(union_vgpr), lds=int(union_lds),
                                   text=int(union_text)))
    metrics, rates = _finish_metrics(hw, wl, p, accepted_base, accepted_new, step, delta_ms,
                                     target_ms, limiting, kernel_metrics, extra)
    if metrics is None:
        checks.add('step_positive', False, 'modeled step positive', 'modeled step <= 0')
        return _result(checks, None)
    base_rate, new_rate, speedup, ceiling = rates
    _claim_checks(checks, p, metrics, base_rate, new_rate, speedup, ceiling)
    timing_floor = kernel_metrics[name].get('timing_us', {}).get('total_us')
    if timing_floor is not None:
        checks.le('physical_floor', Q(timing_floor) / 1000, step + delta_ms,
                  f"fused kernel roofline {float(timing_floor)/1000:.6f} ms fits new step",
                  'fused kernel roofline exceeds proposed step')
    return _result(checks, metrics)


# --------------------------------------------------------------------------------------------
# 2. Async BAR0 overlap
# --------------------------------------------------------------------------------------------
def prove_async_bar0_overlap(hw, model, baseline, p):
    wl = get_workload(baseline, p['workload'])
    checks = Checks()
    step = Q(wl['step_ms'])
    _scope_check(checks, wl, p)
    _plan_vram_checks(checks, hw, model, p)
    kernel_metrics, limiting = _structural_kernel_checks(hw, wl, p, checks)
    row = p['kernels'][0]
    ab = p['async_bar0_overlap']

    local_us = Q(ab['local_compute_us'])
    payload = I(ab['bar0_payload_bytes'])
    syncs = I(ab['bar0_syncs'])
    unidir = Q(hw['pcie_bar0']['unidirectional_gbs'])
    sync_oh = Q(hw['pcie_bar0']['sync_overhead_us_per_allreduce'])

    wire_us = payload / (unidir * 1000)
    sync_us = syncs * sync_oh
    derived_bar0_us = wire_us + sync_us
    checks.equal_num('async_bar0_wire', derived_bar0_us, Q(ab['bar0_us']),
                     f"bar0_us = {int(payload)}/({float(unidir):.3f} GB/s*1000) + "
                     f"{int(syncs)}*{float(sync_oh):.3f} = {float(derived_bar0_us):.6f} us",
                     'declared bar0_us does not match PCIe BAR0 physics')
    serial_us = local_us + derived_bar0_us
    overlapped_us = max(local_us, derived_bar0_us)
    savings_us = serial_us - overlapped_us
    checks.equal_num('async_serial_us', Q(ab['serial_us']), serial_us,
                     f"serial_us = local + bar0 = {float(serial_us):.6f} us",
                     'declared serial_us != local_compute_us + bar0_us')
    checks.equal_num('async_overlapped_us', Q(ab['overlapped_us']), overlapped_us,
                     f"overlapped_us = max(local, bar0) = {float(overlapped_us):.6f} us",
                     'declared overlapped_us != max(local_compute_us, bar0_us)')
    checks.equal_num('async_savings_us', Q(ab['overlap_savings_us']), savings_us,
                     f"overlap_savings_us = min(local, bar0) = {float(savings_us):.6f} us",
                     'declared overlap_savings_us != min(local_compute_us, bar0_us)')
    checks.add('async_savings_positive', savings_us > 0,
               f"overlap saves {float(savings_us):.6f} us/step",
               'overlap saves no time (local_compute_us or bar0_us is zero)')

    eo = ab['epoch_ordering']
    proto = ('monotonic_epochs', 'poll_ge_not_eq', 'sticky_abort',
             'threadfence_system_before_flag', 'drain_stores_before_flag',
             'vmcnt0_before_flag', 'acquire_wbinvl1_vol', 'lockstep_submission')
    missing = [k for k in proto if not eo.get(k)]
    checks.add('bar0_epoch_protocol', not missing,
               "epoch protocol: monotonic, >= poll, sticky abort, threadfence_system, "
               "drain stores, vmcnt0, wbinvl1_vol, lockstep AQL",
               f"epoch ordering protocol violated: {missing}")
    base_epoch = I(eo['base_epoch'])
    in_flight = I(eo['in_flight_epochs'])
    stride = I(eo['epoch_stride'])
    max_epoch = base_epoch + in_flight * stride
    checks.add('bar0_epoch_no_wrap', stride >= 1 and max_epoch < MAX_EPOCH,
               f"base={int(base_epoch)} + inflight={int(in_flight)}*stride={int(stride)} "
               f"= {int(max_epoch)} < 2^29",
               f"epoch wraps or regresses: {int(max_epoch)} >= {MAX_EPOCH} or stride < 1")
    checks.le('bar0_ring_bound', I(eo['ring_tiles']), 64,
              f"ring tiles {eo['ring_tiles']} <= 64", 'BAR0 AR ring stride exceeds 64 tiles')
    checks.add('bar0_timeout_bound', 1 <= Q(eo['host_timeout_ms']) <= 10000,
               f"host deadline {eo['host_timeout_ms']} ms in [1, 10000]",
               f"host deadline {eo['host_timeout_ms']} ms outside [1, 10000]")

    expected_dd = I(p['expected_dispatch_delta'])
    checks.add('dispatch_claim', expected_dd <= I(p['claims']['max_dispatch_delta']),
               f"dispatch delta {int(expected_dd)} <= {p['claims']['max_dispatch_delta']}",
               f"dispatch delta {int(expected_dd)} > {p['claims']['max_dispatch_delta']}")
    _queue_bound(checks, wl, expected_dd, ab.get('added_packets', 0))

    delta_ms = -savings_us / 1000
    checks.equal_num('async_kernel_delta', Q(row['delta_ms']), delta_ms,
                     f"overlapped kernel delta = -{float(-delta_ms):.9f} ms",
                     'kernel row delta_ms != derived overlap savings')
    checks.equal_num('async_step_delta', Q(p['expected_step_ms_delta']), delta_ms,
                     f"step delta = -{float(-delta_ms):.9f} ms",
                     'expected_step_ms_delta != derived overlap savings')

    target_ms, _, _ = _target_buckets(wl, ab['target_buckets'], checks, 'async_target')
    checks.le('async_saving_within_target', savings_us / 1000, target_ms,
              f"saving {float(savings_us/1000):.6f} ms <= target buckets {float(target_ms):.6f} ms",
              'overlap saving exceeds measured target-bucket time')
    accepted_base, accepted_new = _shared_acceptance(checks, wl, p)
    share = target_ms / step
    checks.le('amdahl_roi', Fraction(15, 100), share,
              f"target share {float(share):.2%} >= 15%",
              f"target share {float(share):.2%} < 15% ROI floor")

    extra = dict(kind=KIND_ASYNC, local_compute_us=float(local_us),
                 bar0_wire_us=float(wire_us), bar0_sync_us=float(sync_us),
                 bar0_us=float(derived_bar0_us), serial_us=float(serial_us),
                 overlapped_us=float(overlapped_us), overlap_savings_us=float(savings_us),
                 max_epoch=int(max_epoch), epoch_limit=MAX_EPOCH,
                 added_packets=int(ab.get('added_packets', 0)),
                 epoch_ordering=dict(eo))
    metrics, rates = _finish_metrics(hw, wl, p, accepted_base, accepted_new, step, delta_ms,
                                     target_ms, limiting, kernel_metrics, extra)
    if metrics is None:
        checks.add('step_positive', False, 'modeled step positive', 'modeled step <= 0')
        return _result(checks, None)
    base_rate, new_rate, speedup, ceiling = rates
    _claim_checks(checks, p, metrics, base_rate, new_rate, speedup, ceiling)
    return _result(checks, metrics)


# --------------------------------------------------------------------------------------------
# 3. Phrase-level MTP (variable-length acceptance + verify budget M)
# --------------------------------------------------------------------------------------------
def expected_unique_experts(model, m):
    """Exact E[unique routed experts] over the sealed per-layer keep census."""
    top = I(model['architecture']['n_expert_used'])
    kept = model['prune_summary']['kept_experts_per_layer']
    total = Fraction(0)
    for e in kept:
        ef = Fraction(int(e))
        total += ef * (1 - ((ef - top) / ef) ** int(m))
    return total


def phrase_verify_cost_ms(hw, model, m, efficiency):
    """Exact incremental verify cost (ms) at slot width m from locked FITQ census + BAR0."""
    avg_full = Q(model['prune_summary']['avg_bytes_per_routed_expert_full'])
    tp = Q(hw['topology']['tp'])
    unique = expected_unique_experts(model, m)
    routed_gpu = unique * avg_full / tp
    min_bw = Q(hw['min_gpu_hbm_bw_gbs'])
    eff = Q(efficiency)
    compute_ms = routed_gpu / (min_bw * eff * 1e6)
    n_layer = I(model['architecture']['n_layer'])
    d_model = I(model['architecture']['d_model'])
    payload_per_slot = 2 * n_layer * d_model * 2 * (I(tp) - 1)
    unidir = Q(hw['pcie_bar0']['unidirectional_gbs'])
    bar0_ms = (I(m) - 1) * payload_per_slot / (unidir * 1000) / 1000
    return compute_ms + bar0_ms, unique, routed_gpu


def prove_phrase_mtp(hw, model, baseline, p):
    wl = get_workload(baseline, p['workload'])
    checks = Checks()
    step = Q(wl['step_ms'])
    _scope_check(checks, wl, p)
    memory, _, _ = _plan_vram_checks(checks, hw, model, p)
    kernel_metrics, limiting = _structural_kernel_checks(hw, wl, p, checks)
    pm = p['phrase_mtp']

    total_steps = 0
    weighted = 0
    max_len = 0
    bad_len = []
    for item in pm['phrase_histogram']:
        length = int(I(item['phrase_len']))
        count = int(I(item['steps']))
        if length < 1 or count < 1:
            bad_len.append(length)
            continue
        total_steps += count
        weighted += length * count
        max_len = max(max_len, length)
    checks.add('phrase_histogram_valid', total_steps > 0 and not bad_len,
               f"phrase histogram: {total_steps} steps, max phrase length {max_len}",
               f"empty or invalid phrase histogram (bad lengths={bad_len})")
    e_new = Fraction(weighted, total_steps) if total_steps else Fraction(0)
    accepted_base = Q(wl['accepted_tokens'])
    accepted_new = Q(p['expected_accepted'])
    checks.equal_num('phrase_accept_derived', accepted_new, e_new,
                     f"E[accept] = sum(k*steps)/sum(steps) = {float(e_new):.9f}",
                     'expected_accepted != variable-length phrase expectation')
    m = int(I(pm['verify_budget_M']))
    m0 = int(I(pm['baseline_M']))
    checks.add('phrase_verify_budget',
               1 <= m <= MAX_PHRASE_BUDGET and m >= max_len and m >= m0,
               f"verify budget M={m} in [{m0}, {MAX_PHRASE_BUDGET}] and >= max phrase {max_len}",
               f"verify budget M={m} invalid: baseline_M={m0}, max phrase={max_len}, "
               f"limit={MAX_PHRASE_BUDGET}")
    checks.add('phrase_accept_within_budget', e_new <= m,
               f"E[accept]={float(e_new):.6f} <= verify budget M={m}",
               f"E[accept]={float(e_new):.6f} exceeds verified slots M={m}")
    checks.add('phrase_accept_multiplier', e_new >= accepted_base,
               f"acceptance multiplier {float(e_new/accepted_base):.6f}x >= 1",
               f"phrase acceptance {float(e_new):.6f} regresses below baseline {float(accepted_base):.6f}")

    # Verify-cost physics: routed FITQ expert traffic + incremental BAR0 wire at width M.
    if kernel_metrics:
        first = next(iter(kernel_metrics.values()))
        eff = first['occupancy']['hbm_efficiency']
    else:
        eff = 0.95
    cost_m, unique_m, routed_m = phrase_verify_cost_ms(hw, model, m, eff)
    cost_m0, unique_m0, _ = phrase_verify_cost_ms(hw, model, m0, eff)
    derived_verify_delta = cost_m - cost_m0
    checks.equal_num('verify_cost_derivation', derived_verify_delta,
                     Q(pm['verify_cost_delta_ms']),
                     f"verify cost delta = cost(M={m})-cost(M={m0}) = "
                     f"{float(derived_verify_delta):.9f} ms",
                     'declared verify_cost_delta_ms does not match locked FITQ/BAR0 physics')
    draft_delta = Q(pm['draft_ms_delta'])
    checks.le('draft_cost_nonneg', 0, draft_delta,
              f"draft_ms_delta {float(draft_delta):.6f} ms is non-negative",
              f"draft_ms_delta {float(draft_delta):.6f} ms cannot be negative")
    derived_step_delta = derived_verify_delta + draft_delta
    checks.equal_num('phrase_step_delta', Q(p['expected_step_ms_delta']), derived_step_delta,
                     f"step delta = verify {float(derived_verify_delta):.6f} + draft "
                     f"{float(draft_delta):.6f} = {float(derived_step_delta):.6f} ms",
                     'expected_step_ms_delta != verify cost delta + draft cost')
    for row in p['kernels']:
        checks.add(f'phrase_kernel_delta_zero[{row["name"]}]', Q(row['delta_ms']) == 0,
                   f"{row['name']}: kernel delta 0 (acceptance lift priced in verify budget)",
                   f"{row['name']}: kernel delta {row['delta_ms']} must be 0 (no double counting)")

    aql_delta = int(I(pm['aql_packets_delta']))
    expected_dd = int(I(p['expected_dispatch_delta']))
    checks.add('phrase_dispatch_delta', expected_dd == aql_delta and aql_delta >= 0,
               f"dispatch delta {expected_dd} = AQL packets delta {aql_delta}",
               f"dispatch delta {expected_dd} != non-negative AQL packets delta {aql_delta}")
    checks.add('dispatch_claim', expected_dd <= I(p['claims']['max_dispatch_delta']),
               f"dispatch delta {expected_dd} <= {p['claims']['max_dispatch_delta']}",
               f"dispatch delta {expected_dd} > {p['claims']['max_dispatch_delta']}")
    _queue_bound(checks, wl, expected_dd)

    target_ms, _, _ = _target_buckets(wl, pm['target_buckets'], checks, 'phrase_target')
    share = target_ms / step
    checks.le('amdahl_roi', Fraction(15, 100), share,
              f"target share {float(share):.2%} >= 15%",
              f"target share {float(share):.2%} < 15% ROI floor")

    extra = dict(kind=KIND_PHRASE, baseline_accept=float(accepted_base),
                 phrase_accept=float(e_new),
                 accept_multiplier=float(e_new / accepted_base) if accepted_base > 0 else None,
                 verify_budget_M=m, baseline_M=m0, max_phrase_len=max_len,
                 verify_cost_delta_ms=float(derived_verify_delta),
                 draft_ms_delta=float(draft_delta),
                 routed_bytes_M=int(routed_m) if routed_m.denominator == 1 else float(routed_m),
                 expected_unique_experts_M=float(unique_m),
                 expected_unique_experts_baseline_M=float(unique_m0),
                 aql_packets_delta=aql_delta)
    metrics, rates = _finish_metrics(hw, wl, p, accepted_base, accepted_new, step,
                                     derived_step_delta, target_ms, limiting,
                                     kernel_metrics, extra)
    if metrics is None:
        checks.add('step_positive', False, 'modeled step positive', 'modeled step <= 0')
        return _result(checks, None)
    base_rate, new_rate, speedup, ceiling = rates
    _claim_checks(checks, p, metrics, base_rate, new_rate, speedup, ceiling)
    return _result(checks, metrics)
