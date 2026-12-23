"""Composed Multi-Proposal Compatibility Checker & Mega-Build speedup proof.

Takes any number of individually-PROVED v2 proposals (kernel_delta, fusion_chain,
async_bar0_overlap or phrase_mtp), rejects conflicting flags / kernel signatures /
overlapping measured buckets / acceptance changes / AQL or VRAM or VGPR-LDS-L1I
budget violations, and computes the exact composed end-to-end throughput proof.
"""
from fractions import Fraction
import json
import math

from . import bounded, equations as eq, prover, radical
from .radical import Q, I, Fnum, Checks, same
from .schema import normalize_proposal, get_workload

KERNEL_SIG_FIELDS = (
    'vgpr', 'sgpr', 'lds_bytes', 'dynamic_lds_bytes', 'text_bytes',
    'vgpr_spill_count', 'sgpr_spill_count', 'private_segment_fixed_size',
    'uses_dynamic_stack', 'dispatches', 'block_size', 'grid', 'active_wgs',
    'hbm_bytes', 'ops_dp4a', 'flops_fp16', 'flops_fp32', 'bar0_bytes', 'bar0_syncs',
)


def _norm_flag(value):
    text = str(value).strip().lower()
    if text in ('1', 'on', 'true', 'yes'):
        return '1'
    if text in ('0', 'off', 'false', 'no', ''):
        return '0'
    return text


def _kernel_signature(row):
    sig = {}
    for field in KERNEL_SIG_FIELDS:
        sig[field] = row.get(field)
    sig['abi'] = json.dumps(row.get('abi'), sort_keys=True)
    sig['delta_ms'] = str(Q(row.get('delta_ms', 0)))
    return json.dumps(sig, sort_keys=True)


def _target_kernels(p, wl):
    kind = p.get('kind', 'kernel_delta')
    if kind == radical.KIND_FUSION:
        names = list(p['fusion_chain']['source_buckets'])
    elif kind == radical.KIND_ASYNC:
        names = list(p['async_bar0_overlap']['target_buckets'])
    elif kind == radical.KIND_PHRASE:
        names = list(p['phrase_mtp']['target_buckets'])
    elif 'bounded_quality' in p:
        names = list(p['bounded_quality']['routed_buckets'])
    else:
        names = [row['name'] for row in p['kernels'] if Q(row['delta_ms']) < 0]
    return [name for name in names if name in wl['kernels']]


def compose_proposals(hw, model, baseline, raw_proposals):
    checks = Checks()
    conflicts = []
    normalized = []
    proposal_rows = []
    bounded_ids = []

    # ---- step 1: normalize & independently prove every proposal -----------------------------
    for index, raw in enumerate(raw_proposals):
        try:
            p = normalize_proposal(raw, baseline['workloads'])
        except (ValueError, TypeError, OverflowError) as exc:
            checks.add(f'proposal_schema[{index}]', False, 'valid v2 proposal schema',
                       f'proposal #{index} failed schema: {exc}')
            proposal_rows.append({'index': index, 'id': f'#{index}', 'verdict': 'DISPROVED',
                                  'error': str(exc)})
            continue
        proof = prover.prove_proposal(hw, model, baseline, p)
        board, tier = bounded.scoreboard(proof)
        if board != bounded.SCOREBOARD_LOSSLESS:
            bounded_ids.append((p['id'], tier))
        checks.add(f'proposal_proved[{p["id"]}]', proof['verdict'] == 'PROVED',
                   f"{p['id']} ({p.get('kind', 'kernel_delta')}) independently PROVED "
                   f"({proof['metrics'].get('speedup_x')})",
                   f"{p['id']} is not independently PROVED: {proof.get('disproof_reasons')}")
        normalized.append(p)
        proposal_rows.append({
            'id': p['id'], 'kind': p.get('kind', 'kernel_delta'), 'workload': p['workload'],
            'verdict': proof['verdict'],
            'proposal_verdict': proof['verdict'],
            'speedup_x': proof['metrics'].get('speedup_x'),
            'expected_step_ms_delta': p['expected_step_ms_delta'],
            'expected_accepted': p.get('expected_accepted'),
            'expected_dispatch_delta': p['expected_dispatch_delta'],
            'claims': dict(p['claims']),
        })

    if not normalized:
        checks.add('proposals_present', False, 'at least one valid proposal',
                   'no valid proposals supplied')
        failed = [c['reason'] for c in checks.items if not c['passed']]
        return dict(verdict='DISPROVED', proof_checks=checks.items,
                    disproof_reasons=failed, conflicts=conflicts,
                    proposals=proposal_rows, composed={}, aggregate={},
                    metrics={'proposal_count': len(raw_proposals), 'composed_speedup_x': None})

    # ---- step 1b: quality scoreboards ---------------------------------------------------------
    # Lossless members are bit-exact, so one bounded member's measured quality still covers the
    # composed arm. Two bounded members would need a joint measurement: refuse.
    if bounded_ids:
        checks.add('bounded_quality_single', len(bounded_ids) == 1,
                   f'one bounded-quality member {bounded_ids[0]}; composition is on the bounded scoreboard',
                   f'{len(bounded_ids)} bounded-quality members {bounded_ids} need one joint quality measurement')

    # ---- step 2: compatibility conflicts ----------------------------------------------------
    ids = [p['id'] for p in normalized]
    dup_ids = sorted({pid for pid in ids if ids.count(pid) > 1})
    checks.add('unique_proposal_ids', not dup_ids, 'proposal ids are unique',
               f'duplicate proposal ids: {dup_ids}')
    if dup_ids:
        conflicts.append({'type': 'duplicate_id', 'ids': dup_ids})

    id_set = set(ids)
    for p in normalized:
        declared = [cid for cid in p.get('conflicts_with', []) if cid in id_set]
        declared = [cid for cid in declared if cid != p['id']]
        checks.add(f'no_declared_conflict[{p["id"]}]', not declared,
                   f"{p['id']}: no declared conflict partner present",
                   f"{p['id']} declares conflict with present proposal(s) {declared}")
        if declared:
            conflicts.append({'type': 'declared_conflict', 'id': p['id'], 'with': declared})

    # flags: same flag name with differing on/off/value is a conflict
    flags_seen = {}
    for p in normalized:
        for row in p.get('flags', []):
            flags_seen.setdefault(row['name'], []).append((p['id'], _norm_flag(row['value'])))
    resolved_flags = {}
    for fname, entries in sorted(flags_seen.items()):
        values = sorted({val for _, val in entries})
        if len(values) > 1:
            conflicts.append({'type': 'flag_conflict', 'flag': fname,
                              'assignments': [{'id': pid, 'value': val} for pid, val in entries]})
        resolved_flags[fname] = values[0] if len(values) == 1 else values
        checks.add(f'flag_compatible[{fname}]', len(values) == 1,
                   f"flag {fname}={values[0] if values else None} consistent across proposals",
                   f"flag {fname} conflicting values: {entries}")

    # kernel signatures: identical kernel name may only appear with identical resource claims
    kernel_map = {}
    for p in normalized:
        for row in p['kernels']:
            kernel_map.setdefault(row['name'], []).append((p['id'], row))
    union_kernels = []
    for kname, entries in sorted(kernel_map.items()):
        sigs = {_kernel_signature(row) for _, row in entries}
        ok = len(sigs) == 1
        checks.add(f'kernel_signature[{kname}]', ok,
                   f"{kname}: identical resource claims across {len(entries)} proposal(s)",
                   f"{kname}: conflicting resource claims across {[pid for pid, _ in entries]}")
        if not ok:
            conflicts.append({'type': 'kernel_conflict', 'kernel': kname,
                              'proposals': [pid for pid, _ in entries]})
        union_kernels.append(entries[0][1])

    # target bucket overlap: two proposals cannot both eliminate the same measured ms bucket
    bucket_owners = {}
    for p in normalized:
        wl = get_workload(baseline, p['workload'])
        for bucket in _target_kernels(p, wl):
            bucket_owners.setdefault((p['workload'], bucket), []).append(p['id'])
    for (wl_name, bucket), owners in sorted(bucket_owners.items()):
        if len(owners) > 1:
            conflicts.append({'type': 'target_overlap', 'workload': wl_name,
                              'bucket': bucket, 'proposals': owners})
            checks.add(f'target_disjoint[{wl_name}:{bucket}]', False,
                       f'{wl_name}:{bucket} owned by one proposal',
                       f'{wl_name}:{bucket} targeted by multiple proposals {owners}')
        else:
            checks.add(f'target_disjoint[{wl_name}:{bucket}]', True,
                       f'{wl_name}:{bucket} targeted only by {owners[0]}')

    # Buckets of fused kernels share source stages with other buckets: the same launches cannot be saved twice.
    # Only reported when it happens, so that answers without such buckets stay as they were.
    def stages(wl_name, bucket):
        row = get_workload(baseline, wl_name)['kernels'][bucket]
        return set(row.get('sources', [bucket]))
    owned = sorted(bucket_owners.items())
    for i, ((wl_a, a), owners_a) in enumerate(owned):
        for (wl_b, b), owners_b in owned[i+1:]:
            shared = stages(wl_a, a) & stages(wl_b, b) if wl_a == wl_b else set()
            if shared and set(owners_a) != set(owners_b):
                rows = get_workload(baseline, wl_a)['kernels']
                need = {s: sum(rows[x].get('source_calls', {}).get(s, rows[x]['calls']) for x in (a, b)) for s in shared}
                over = sorted(s for s in shared if s not in rows or need[s] > rows[s]['calls'])
                if over:
                    who = sorted({*owners_a, *owners_b})
                    conflicts.append({'type': 'source_overlap', 'workload': wl_a, 'buckets': [a, b],
                                      'sources': over, 'proposals': who})
                    checks.add(f'source_disjoint[{wl_a}:{a}+{b}]', False, 'source stages owned once',
                               f'{wl_a}: {a} and {b} both change the measured stages {over} (proposals {who})')

    # acceptance changes per workload: at most one proposal may alter acceptance
    acceptance_changes = {}
    for p in normalized:
        wl = get_workload(baseline, p['workload'])
        base_acc = Q(wl['accepted_tokens'])
        if Q(p['expected_accepted']) != base_acc:
            acceptance_changes.setdefault(p['workload'], []).append(p['id'])
    for wl_name, owners in sorted(acceptance_changes.items()):
        if len(owners) > 1:
            conflicts.append({'type': 'acceptance_conflict', 'workload': wl_name,
                              'proposals': owners})
            checks.add(f'acceptance_single_owner[{wl_name}]', False,
                       f'{wl_name}: one acceptance-changing proposal',
                       f'{wl_name}: multiple acceptance-changing proposals {owners}')
        else:
            checks.add(f'acceptance_single_owner[{wl_name}]', True,
                       f'{wl_name}: acceptance changed only by {owners[0]}')

    # ---- step 3: combined VRAM + union VGPR/LDS/.text/L1I budgets ---------------------------
    plan = model['resident_ledger']
    m = max(p.get('M', plan['min_m']) for p in normalized)
    stride = max(p.get('row_bytes', plan['row_bytes']) for p in normalized)
    extra = sum(p.get('extra_vram_bytes', 0) for p in normalized)
    memory = eq.calc_vram_admission(hw, model, m, stride, extra)
    checks.add('composed_vram', memory['fits'] and m in plan['probed_widths'] and
               stride >= plan['row_bytes'],
               f"combined M={m}, stride={stride}, extra={extra} B admitted; margins {memory['margins']}",
               f"combined VRAM/admission failed: M={m}, stride={stride}, extra={extra}, "
               f"margins {memory['margins']}")

    isa = hw['isa_constants']
    for row in union_kernels:
        name = row['name']
        lds = row['lds_bytes'] + row['dynamic_lds_bytes']
        occ = eq.calc_occupancy(hw, row['vgpr'], row['sgpr'], lds, row['block_size'])
        checks.add(f'union_register_bound[{name}]',
                   row['vgpr'] <= isa['vgpr_per_simd'] and row['sgpr'] <= eq.MAX_SGPR,
                   f"{name}: VGPR={row['vgpr']}, SGPR={row['sgpr']}",
                   f"{name}: VGPR/SGPR exceed gfx906 limits")
        checks.add(f'union_lds_bound[{name}]', occ['lds_alloc_bytes'] <= isa['lds_bytes_per_cu'],
                   f"{name}: allocated LDS {occ['lds_alloc_bytes']} B",
                   f"{name}: LDS {occ['lds_alloc_bytes']} > {isa['lds_bytes_per_cu']} B")
        checks.add(f'union_occupancy_bound[{name}]', occ['active_waves_per_cu'] >= 16,
                   f"{name}: {occ['active_waves_per_cu']} waves/CU",
                   f"{name}: residency {occ['active_waves_per_cu']} < 16 waves/CU")
        checks.add(f'union_l1i_bound[{name}]',
                   row['text_bytes'] <= min(16384, isa['l1i_bytes_per_cu']),
                   f"{name}: .text {row['text_bytes']} B <= 16384 B",
                   f"{name}: .text {row['text_bytes']} > 16384 B")
        checks.add(f'union_clean_segments[{name}]',
                   not (row['vgpr_spill_count'] or row['sgpr_spill_count'] or
                        row['private_segment_fixed_size'] or row['uses_dynamic_stack']),
                   f"{name}: zero spills / private scratch / dynamic stack",
                   f"{name}: spills or private scratch present")
        grid, active, block = row['grid'], row['active_wgs'], row['block_size']
        checks.add(f'union_launch_geometry[{name}]',
                   block <= eq.MAX_THREADS and grid * block < 2**32 and
                   0 <= (grid - active) * 100 <= 15 * grid,
                   f"{name}: launch geometry {grid}x{block}, <=15% empty WGs",
                   f"{name}: invalid launch geometry or >15% empty WGs")

    # ---- step 4: per-workload composed end-to-end proof ------------------------------------
    affected = sorted({p['workload'] for p in normalized})
    composed = {}
    speedups = []
    for wl_name in affected:
        wl = get_workload(baseline, wl_name)
        props = [p for p in normalized if p['workload'] == wl_name]
        base_step = Q(wl['step_ms'])
        base_acc = Q(wl['accepted_tokens'])
        total_delta = sum((Q(p['expected_step_ms_delta']) for p in props), Fraction(0))
        step_new = base_step + total_delta

        factor = Fraction(1)
        for p in props:
            prop_acc = Q(p['expected_accepted'])
            if prop_acc != base_acc:
                factor *= prop_acc / base_acc
        acc_new = base_acc * factor

        target_names = set()
        for p in props:
            target_names.update(_target_kernels(p, wl))
        missing = sorted(name for name in target_names if name not in wl['kernels'])
        checks.add(f'composed_targets_measured[{wl_name}]', not missing,
                   f"{wl_name}: all {len(target_names)} targeted buckets exist",
                   f"{wl_name}: missing target buckets {missing}")
        target_ms = sum((Q(wl['kernels'][name]['total_ms'])
                         for name in target_names if name in wl['kernels']), Fraction(0))
        floor = base_step - target_ms
        checks.add(f'composed_step_positive[{wl_name}]', step_new > 0,
                   f"{wl_name}: composed step {float(step_new):.6f} ms > 0",
                   f"{wl_name}: composed step {float(step_new):.6f} ms <= 0")
        checks.add(f'composed_floor[{wl_name}]', floor > 0 and step_new >= floor,
                   f"{wl_name}: composed step {float(step_new):.6f} >= Amdahl floor {float(floor):.6f} ms",
                   f"{wl_name}: composed step {float(step_new):.6f} undercuts floor {float(floor):.6f} ms")

        base_rate = base_acc * 1000 / base_step
        if step_new > 0 and acc_new > 0:
            new_rate = acc_new * 1000 / step_new
            speedup = new_rate / base_rate
            ceiling = acc_new * 1000 / floor if floor > 0 else None
            speedups.append(speedup)
        else:
            new_rate, speedup, ceiling = None, None, None
            checks.add(f'composed_rate[{wl_name}]', False,
                       f'{wl_name}: positive composed rate', f'{wl_name}: non-positive step/acceptance')
        checks.add(f'composed_gain[{wl_name}]', speedup is not None and speedup > 1,
                   f"{wl_name}: {float(base_rate):.6f} -> {float(new_rate or 0):.6f} tok/s "
                   f"({float(speedup or 0):.4f}x)",
                   f"{wl_name}: no net composed speedup ({float(speedup or 0):.4f}x)")
        if ceiling is not None and new_rate is not None:
            checks.add(f'composed_within_amdahl[{wl_name}]', new_rate <= ceiling,
                       f"{wl_name}: composed {float(new_rate):.6f} <= ceiling {float(ceiling):.6f} tok/s",
                       f"{wl_name}: composed {float(new_rate):.6f} > ceiling {float(ceiling):.6f} tok/s")
        composed[wl_name] = {
            'proposals': [p['id'] for p in props],
            'baseline_step_ms': float(base_step),
            'proposed_step_ms': float(step_new),
            'delta_ms': float(total_delta),
            'baseline_accepted': float(base_acc),
            'proposed_accepted': float(acc_new),
            'accepted_multiplier': float(factor),
            'baseline_tok_s': float(base_rate),
            'proposed_tok_s': None if new_rate is None else float(new_rate),
            'speedup_x': None if speedup is None else float(speedup),
            'gain_pct': None if speedup is None else float((speedup - 1) * 100),
            'amdahl_ceiling_tok_s': None if ceiling is None else float(ceiling),
            'target_baseline_ms': float(target_ms),
            'target_buckets': sorted(target_names),
        }

    if speedups and all(s > 0 for s in speedups):
        geo = math.exp(sum(math.log(float(s)) for s in speedups) / len(speedups))
        min_s, max_s = min(speedups), max(speedups)
    else:
        geo = None
        min_s = max_s = None

    aggregate = {
        'workload_count': len(affected),
        'composed_speedup_x': None if geo is None else float(geo),
        'min_workload_speedup_x': None if min_s is None else float(min_s),
        'max_workload_speedup_x': None if max_s is None else float(max_s),
        'definition': 'geometric mean of per-workload composed end-to-end tok/s speedups',
    }

    failed = [c for c in checks.items if not c['passed']]
    quality = {}
    if bounded_ids:
        quality = dict(scoreboard=bounded.SCOREBOARD_BOUNDED,
                       quality_tier=max((t for _, t in bounded_ids), key=lambda t: eq.QUALITY_TIERS[t]['rank']))
    return {
        **quality,
        'verdict': 'PROVED' if not failed else 'DISPROVED',
        'proof_checks': checks.items,
        'disproof_reasons': [c['reason'] for c in failed],
        'conflicts': conflicts,
        'proposals': proposal_rows,
        'composed': composed,
        'aggregate': aggregate,
        'flags': resolved_flags,
        'union_kernels': sorted(kernel_map),
        'vram': {
            'resident_M': int(m), 'row_bytes': int(stride),
            'extra_vram_bytes': int(extra), 'margins': memory['margins'],
            'fits': memory['fits'],
        },
        'metrics': {
            'proposal_count': len(normalized),
            'invalid_proposal_count': len(raw_proposals) - len(normalized),
            'conflict_count': len(conflicts),
            'composed_speedup_x': None if geo is None else float(geo),
            'min_workload_speedup_x': None if min_s is None else float(min_s),
            'max_workload_speedup_x': None if max_s is None else float(max_s),
            'total_extra_vram_bytes': int(extra),
            'resident_M': int(m),
        },
    }
