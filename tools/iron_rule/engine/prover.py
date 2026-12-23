"""Fail-closed, conditional math proofs. A resource hypothesis never authorizes code."""
import math
from . import bounded, equations as eq, radical
from .schema import normalize_proposal


def _unavailable_metrics():
    # Keep the CLI/audit output shape stable. Missing evidence is not a zero.
    return dict.fromkeys(('baseline_step_ms', 'proposed_step_ms', 'baseline_tok_s',
                          'proposed_tok_s', 'gain_pct', 'amdahl_max_tok_s', 'limiting_bound'))


def disproof(reason, name='schema'):
    return dict(verdict='DISPROVED', proof_checks=[dict(name=name, passed=False, reason=reason)],
                metrics=_unavailable_metrics(), disproof_reasons=[reason])


def prove_proposal(hw, model, baseline, proposal_dict):
    try:
        p = normalize_proposal(proposal_dict, baseline['workloads'])
    except (ValueError, TypeError, OverflowError) as exc:
        return disproof(str(exc))
    try:
        kind = p.get('kind', 'kernel_delta')
        if p.get('quality_tier', 'lossless') != 'lossless':
            # Separate bounded-quality scoreboard (Rung 1/2); never funds a lossless claim.
            return bounded.prove_bounded(hw, model, baseline, p)
        if kind == radical.KIND_FUSION:
            return radical.prove_fusion_chain(hw, model, baseline, p)
        if kind == radical.KIND_ASYNC:
            return radical.prove_async_bar0_overlap(hw, model, baseline, p)
        if kind == radical.KIND_PHRASE:
            return radical.prove_phrase_mtp(hw, model, baseline, p)
        return _prove(hw, model, baseline, p)
    except (ValueError, LookupError, TypeError, ArithmeticError) as exc:
        return disproof(f'missing or invalid evidence: {exc}', 'evidence')


def _prove(hw, model, baseline, p):
    workload, rows, claims = p['workload'], p['kernels'], p['claims']
    wl = baseline['workloads'][workload]
    checks = []
    metrics = dict(_unavailable_metrics(), arm=wl.get('arm', workload), kernels={},
                   baseline_step_ms=wl['step_ms'], baseline_tok_s=wl['accepted_tokens']*1000/wl['step_ms'])

    def check(name, passed, reason, kernel=None):
        item = dict(name=name, passed=bool(passed), reason=reason)
        if kernel is not None:
            item['kernel'] = kernel
        checks.append(item)

    def result(success):
        failed = [c['reason'] for c in checks if not c['passed']]
        return dict(verdict='DISPROVED' if failed else success, proof_checks=checks,
                    disproof_reasons=failed, metrics=metrics)

    check('scope', p['scope'] == wl.get('scope', 'token' if 'prompt_tokens' in wl else 'step'),
          f"{workload}: {p['scope']} units")
    check('acceptance', p['expected_accepted'] <= wl['accepted_tokens'],
          f"acceptance {p['expected_accepted']} <= observed {wl['accepted_tokens']}; no unpriced increase")
    plan = model['resident_ledger']
    m, stride = p.get('M', plan['min_m']), p.get('row_bytes', plan['row_bytes'])
    check('resident_plan', m in plan['probed_widths'] and stride >= plan['row_bytes'],
          f"{plan.get('widths_note', 'W37 calibrated widths')} {plan['probed_widths']}, minimum stride {plan['row_bytes']} B")
    memory = eq.calc_vram_admission(hw, model, m, stride, p.get('extra_vram_bytes', 0))
    metrics['vram'] = memory
    check('vram_bound', memory['fits'], f"all ranks incl RX/values; byte margins {memory['margins']}")
    check('dispatch_claim', p['expected_dispatch_delta'] <= claims['max_dispatch_delta'],
          f"dispatch delta {p['expected_dispatch_delta']} <= {claims['max_dispatch_delta']}")
    if 'launches' in wl and 'fences' in wl:
        packets = wl['launches'] + p['expected_dispatch_delta'] + wl['fences']
        check('queue_bound', wl['fences'] < packets < eq.AQL_PACKETS,
              f"declared step requires {packets} packets including {wl['fences']} fences")
    sources, deltas, timings = set(), {}, []
    launch_delta = 0
    for row in rows:
        name = row['name']
        def test(key, ok, reason):
            check(key, ok, f'{name}: {reason}', name)

        lds = row['lds_bytes'] + row['dynamic_lds_bytes']
        occ = eq.calc_occupancy(hw, row['vgpr'], row['sgpr'], lds, row['block_size'])
        detail = metrics['kernels'][name] = {'occupancy': occ}
        test('register_bound', row['vgpr'] <= hw['isa_constants']['vgpr_per_simd'] and
             row['sgpr'] <= eq.MAX_SGPR, f"VGPR={row['vgpr']}, SGPR={row['sgpr']}")
        test('lds_bound', occ['lds_alloc_bytes'] <= hw['isa_constants']['lds_bytes_per_cu'],
             f"allocated LDS {occ['lds_alloc_bytes']} B")
        test('occupancy_bound', occ['active_waves_per_cu'] >= 8,
             f"whole-WG residency {occ['active_waves_per_cu']} >= 8 waves/CU")
        test('l1i_bound', row['text_bytes'] <= 65536,
             f"section {row['text_bytes']} <= 65536 B (64 KiB multi-phase megakernel cap)")
        for field in ('vgpr_spill_count', 'sgpr_spill_count', 'private_segment_fixed_size', 'uses_dynamic_stack'):
            test(field, not row[field], f'{field}={row[field]} must be zero/false')
        grid, active, block = row['grid'], row['active_wgs'], row['block_size']
        test('launch_geometry', block <= eq.MAX_THREADS and grid*block < 2**32,
             f'{grid} groups x {block} threads must fit AQL')
        test('empty_wg_bound', 0 <= (grid-active)*100 <= 50*grid,
             f'{grid-active}/{grid} empty groups, limit 50%')
        if occ['active_wgs_per_cu'] and grid >= active:
            timing = eq.calc_kernel_time_us(hw, row)
            timings.append(timing)
            detail['timing_us'] = timing
            test('step_floor', timing['total_us']/1000 <= wl['step_ms']+p['expected_step_ms_delta'],
                 f"{timing['total_us']} us floor must fit the entire step")
        bucket = wl['kernels'].get(name)
        if bucket is None:
            test('measured_target', False, f'no measured target in {workload}')
            continue
        members = set(bucket.get('sources', [name]))
        test('disjoint_targets', bool(members) and sources.isdisjoint(members),
             f'non-overlapping sources {sorted(members)}')
        sources.update(members)
        calls, ms = bucket['calls'], bucket['total_ms']
        launch_delta += row['dispatches'] - calls
        test('positive_bucket', ms + row['delta_ms'] > 0, f"{ms} + {row['delta_ms']} ms must be positive")
        if 'timing_us' in detail:
            floor = detail['timing_us']['total_us']/1000
            test('physical_floor', ms + row['delta_ms'] >= floor,
                 f"{ms + row['delta_ms']} ms must cover {floor} ms service floor")
        binding = bucket.get('plan')
        if binding is None:
            # Diagnostic ceiling only. Never promote unbound wall-time estimates.
            test('plan', False, 'no sealed launch/ABI plan')
            deltas[name] = row['delta_ms']
            continue
        test('plan', all(binding[k] == row[k] for k in ('grid', 'active_wgs', 'block_size', 'dispatches')),
             'absolute launch geometry must match sealed plan')
        test('abi', row['abi'] == binding['abi'], 'kernarg size and hidden X offset must match sealed plan')
        test('work_floor', row['hbm_bytes'] >= binding['min_hbm_bytes'] and
             row['ops_dp4a'] >= binding['min_ops_dp4a'], 'must retain modeled weight and operation demand')
        # Only account for savings from sealed launch/grid changes. Keep residual work
        # unchanged; charge incremental serialized wire time. Roofline is a lower
        # bound, not a latency prediction or permission to delete residual service.
        removed = (binding.get('grid_before', binding['grid'])-binding['grid'])*calls
        exposure = binding.get('empty_wg_exposure', 1)
        if not 0 <= exposure <= 1:
            raise ValueError('invalid exposure')
        delta = (eq.launch_us(hw, binding['dispatches']) - eq.launch_us(hw, calls)
                 - eq.empty_wg_us(hw, removed)*exposure
                 + eq.bar0_us(hw, row['bar0_bytes'], row['bar0_syncs']))/1000
        detail.update(modeled_delta_ms=delta, removed_wgs=removed, baseline_calls=calls)
        test('modeled_delta', math.isclose(delta, row['delta_ms'], rel_tol=1e-14, abs_tol=0),
             f"declared {row['delta_ms']} ms vs derived {delta} ms")
        deltas[name] = delta

    if timings:
        metrics['limiting_bound'] = max(timings, key=lambda t: t['total_us'])['limiting_bound']
    if len(deltas) != len(rows):
        return result('DISPROVED')
    if 'launches' not in wl or 'fences' not in wl:
        check('dispatch_count_bound', False, 'no sealed step packet budget')
    else:
        launches = wl['launches'] + launch_delta
        check('dispatch_count_bound', launch_delta == p['expected_dispatch_delta'] and
              launch_delta <= claims['max_dispatch_delta'] and
              0 < launches and launches + wl['fences'] < eq.AQL_PACKETS,
              f"{wl['launches']} + ({launch_delta}) + {wl['fences']} fences < {eq.AQL_PACKETS}; "
              f"declared delta {p['expected_dispatch_delta']}")
    declared = p['expected_step_ms_delta']
    check('step_delta', math.isclose(declared, math.fsum(deltas.values()), rel_tol=1e-14, abs_tol=0)
          and wl['step_ms']+declared > 0, 'positive step and sum of derived bucket changes required')
    step = eq.calc_step_and_tok_s(hw, model, baseline, workload, deltas, p['expected_accepted'])
    speed, ceiling = step['speedup_x'], step['amdahl_ceiling_tok_s']
    new, before = step['proposed_tok_s'], step['baseline_tok_s']
    metrics.update(step, gain_pct=(speed-1)*100, amdahl_max_tok_s=ceiling)
    if (all(dt == 0 for dt in deltas.values()) and declared == 0 and
            p['expected_accepted'] == wl['accepted_tokens'] and claims['min_speedup'] == 1 and
            'target_tok_s' not in p):
        return result('HYPOTHESIS')
    target = p.get('target_tok_s', new)
    share = step['target_baseline_ms']/step['baseline_step_ms']
    check('amdahl_roi', share >= .15 and max(target, new) <= ceiling,
          f'{share:.2%} target share >= 15%; modeled and claimed rates <= {ceiling} tok/s')
    check('net_speedup_bound', new > before and speed >= claims['min_speedup'] and new >= target,
          f"{before} -> {new} tok/s; require gain, target {target}, speedup >= {claims['min_speedup']}")
    return result('PROVED')
