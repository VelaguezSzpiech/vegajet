#!/usr/bin/env python3
"""Offline gfx906 code object -> static Iron Rule IR and re-liftable hypotheses."""
import argparse
from decimal import Decimal
from fnmatch import fnmatchcase
from fractions import Fraction
import json
from math import prod
from pathlib import Path
import struct
import subprocess
import sys

if __package__:
    from . import gfx906 as isa, iron_rule_compiler_gate as gate
else:
    import gfx906 as isa
    import iron_rule_compiler_gate as gate

OBJDUMPS = isa.OBJDUMPS
instruction_mix = isa.instruction_mix
WORKLOADS = ('repeat128', 'prose64', 'code64', 'raw_m1', 'prefill3200')


def scenario(r, hw, threads=None, dynamic=0):
    required = r['required_workgroup_size']
    if required:
        isa.require(threads in (None, prod(required)), 'conflicting required WG')
        threads, source = prod(required), 'required'
    elif threads is not None:
        source = 'user'
    elif r['name'] in isa.HOST_WG:
        threads, source = isa.HOST_WG[r['name']], 'host'
    else:
        threads, source = min(256, r['max_flat_workgroup_size']), 'assumed'
    isa.require(0 < threads <= r['max_flat_workgroup_size'], f"{r['name']}: illegal threads per WG: {threads}")
    return dict(source=source, **isa.residency(hw, r['allocated_vgpr'], r['allocated_sgpr'],
                                              r['lds_bytes'], threads, dynamic))


def math_ir(r, c, hw, threads=None, dynamic=0):
    x, waits = c['vmem_x4_loads'], c['s_waitcnt_vmcnt0']
    vm = x + c['vmem_other_loads'] + c['vmem_stores'] + c['vmem_atomics']
    valu = c['valu_dp4a'] + c['valu_fma'] + c['valu_other']
    lds = c['lds_reads'] + c['lds_writes']
    xw = isa.ratio(c)
    cache = hw['isa_constants']['l1i_bytes_per_cu']
    pct = 100 * r['symbol_bytes'] / cache
    wg = scenario(r, hw, threads, dynamic)
    t = wg['threads_per_wg']
    head = dict(can_gain_tier=False, target_vgpr_cap=None, vgpr_drop=None,
                target_waves_per_simd=None, target_waves_per_cu=None)
    for tier in sorted(hw['vgpr_occupancy_table'], key=lambda row: -row['vgpr_max']):
        cap = tier['vgpr_max']
        if cap >= r['vgpr_count']:
            continue
        after = isa.residency(hw, cap, r['allocated_sgpr'], r['lds_bytes'], t, dynamic)
        if after['waves_per_cu'] > wg['waves_per_cu']:
            head.update(can_gain_tier=True, target_vgpr_cap=cap, vgpr_drop=r['vgpr_count'] - cap,
                        target_waves_per_simd=after['waves_per_cu'] / hw['isa_constants']['simd_per_cu'],
                        target_waves_per_cu=after['waves_per_cu'])
            break
    # Keep a visible warning even if the actual descriptor reservation already
    # rules out a note-only LDS target (notably dense Q8/W4A8).
    note = isa.residency(hw, r['vgpr_count'], r['sgpr_count'], r['lds_bytes'], t, dynamic)
    cap = wg['lds_target_bytes']
    if cap is None:
        cap = note['lds_target_bytes']
    layout = dict(max_ds_offset=c['max_ds_offset'], max_ds_end=c['max_ds_end'],
                  note_only_target_bytes=note['lds_target_bytes'],
                  requires_relayout=cap is not None and c['max_ds_end'] > cap,
                  exceeds_allocation=c['max_ds_end'] > r['lds_bytes'] + dynamic)
    if pct > 90:
        profile = 'L1I_PRESSURE'
    elif wg['waves_per_cu'] < 16:
        profile = 'OCCUPANCY_CAPPED'
    elif c['s_barrier'] >= 4 and 200 * c['s_barrier'] >= c['total_instructions']:
        profile = 'BARRIER_BOUND'
    elif vm and waits and xw < Fraction(5, 2) and valu < 48 * vm:
        profile = 'VMEM_LATENCY'
    else:
        profile = 'COMPUTE_DENSE'
    return dict(vmem_ops=vm, valu_ops=valu, lds_ops=lds, x4_per_wait=float(xw) if xw is not None else None,
                x4_per_wait_exact=str(xw) if xw is not None else None,
                lds_to_vmem_ratio=lds / vm if vm else None, valu_to_vmem_ratio=valu / vm if vm else None,
                l1i_utilization_pct=pct, occupancy_headroom=head, wg_scenario=wg, lds_layout=layout,
                missing_drains=list(isa.missing_drains(c)), limiting_profile=profile)


def proposals(r, c, ir, hw, workload, digest):
    name = r['name']
    head, wg = ir['occupancy_headroom'], ir['wg_scenario']
    if ir['missing_drains'] or ir['lds_layout']['exceeds_allocation'] or not wg['resident_wgs']:
        return
    base = dict(vgpr=r['vgpr_count'], sgpr=r['sgpr_count'], lds_bytes=r['lds_bytes'],
                text_bytes=r['symbol_bytes'], threads_per_wg=wg['threads_per_wg'],
                dynamic_lds_bytes=wg['dynamic_lds_bytes'], private_segment_fixed_size=r['scratch_bytes'],
                vgpr_spill_count=r['vgpr_spill_count'], sgpr_spill_count=r['sgpr_spill_count'])
    targets = []
    if head['can_gain_tier']:
        targets.append(('vgpr_count', r['vgpr_count'], head['target_vgpr_cap'],
                        {'vgpr': head['target_vgpr_cap']}))
    if wg['lds_target_bytes'] is not None:
        targets.append(('lds_bytes', r['lds_bytes'], wg['lds_target_bytes'],
                        {'lds_bytes': wg['lds_target_bytes']}))
    if ir['l1i_utilization_pct'] > 90:
        cap = hw['isa_constants']['l1i_bytes_per_cu'] * 9 // 40 * 4
        targets.append(('text_bytes', r['symbol_bytes'], cap, {'text_bytes': cap}))
    waits = c['s_waitcnt_vmcnt0']
    if waits >= 2 and c['vmem_x4_loads'] and isa.ratio(c) < Fraction(5, 2):
        target = max(1, waits - (waits + 4) // 5, 2 * c['vmem_x4_loads'] // 5)
        targets.append(('s_waitcnt_vmcnt0', waits, target, {}))
    if c['s_barrier'] >= 2:
        targets.append(('s_barrier', c['s_barrier'], c['s_barrier'] - 1, {}))
    if not targets and c['s_waitcnt_lgkmcnt0'] >= 2:
        n = c['s_waitcnt_lgkmcnt0']
        targets.append(('s_waitcnt_lgkmcnt0', n, n - 1, {}))
    for key, before, target, changes in targets:
        spec = base | changes
        lever = dict(metric=key, before=before, op='<=', target=target)
        if key == 's_waitcnt_vmcnt0':
            lever.update(min_x4_loads=c['vmem_x4_loads'], target_x4_per_wait=str(Fraction(c['vmem_x4_loads'], target)))
        if key == 'vgpr_count':
            lever.update(target_waves_per_simd=head['target_waves_per_simd'],
                         target_waves_per_cu=head['target_waves_per_cu'])
        if key == 'lds_bytes':
            after = isa.residency(hw, r['allocated_vgpr'], r['allocated_sgpr'], target,
                                  wg['threads_per_wg'], wg['dynamic_lds_bytes'])
            if after['waves_per_cu'] <= wg['waves_per_cu']:
                continue
            lever.update(target_waves_per_cu=after['waves_per_cu'])
        kernel = {k: spec[k] for k in ('vgpr', 'sgpr', 'lds_bytes', 'text_bytes')}
        kernel.update(name=name, block_size=spec['threads_per_wg'], delta_ms=0)
        yield dict(schema_version='1.0', id=f'{digest[:12]}:{name}:{key}', verdict='HYPOTHESIS',
                   baseline_sha256=digest, title=f'{name}: {key} {before} -> <= {target}',
                   workload=workload, kernels=[kernel], kernel_spec=spec, lever=lever,
                   requires_lds_relayout=key == 'lds_bytes' and ir['lds_layout']['requires_relayout'],
                   wg_source=wg['source'], delta_launches=0,
                   abi=dict(kernarg_bytes=r['kernarg_bytes'], hidden_block_count_x_offset=r['hidden_block_count_x_offset']),
                   code_constraints=dict(max_vgpr=spec['vgpr'], max_text_bytes=spec['text_bytes'], max_spills=0))


def lift(path, hw, threads=None, workload=None, dynamic=0):
    obj = isa.snapshot(path)
    for r in obj['kernels']:
        c = r['instruction_mix']
        ir = math_ir(r, c, hw, threads, dynamic)
        waves = ir['wg_scenario']['waves_per_cu']
        r.update(waves_per_simd=waves / hw['isa_constants']['simd_per_cu'], waves_per_cu=waves, math_ir=ir,
                 reconfiguration_proposals=list(proposals(r, c, ir, hw, workload or 'repeat128', obj['sha256'])))
    return obj


def catalog(hw_path, paths, threads=None, workload=None, dynamic=0):
    hw, digest = isa.sealed_hw(hw_path)
    files = [lift(p, hw, threads, workload, dynamic) for p in sorted(paths)]
    return dict(schema_version='1.0', arch=hw['arch'], hw_id=hw['spec_id'], hw_sha256=digest, files=files,
                file_count=len(files), kernel_count=sum(len(f['kernels']) for f in files),
                definitions=dict(waves='whole-WG residency under locked policy; waves_per_simd is CU average',
                                 wg_scenario='descriptor VGPR4 + SGPR16 + LDS512 + whole WGs; host where known',
                                 text_bytes='legacy alias for symbol_bytes; text_section_bytes includes siblings/padding',
                                 x4_per_wait='all VMEM load_dwordx4 / vmcnt(0) drains, null if no drains',
                                 max_ds_offset='maximum static LDS displacement (bytes); max_ds_end includes access width, excludes register base',
                                 vmem_ops='loads + stores + VMEM atomics; zero denominator -> null',
                                 global_atomics_or_bar0_ops='global-space atomics or glc+slc transfers; peer address unknown',
                                 proposals='Static hypotheses only; workload is a scenario, not measured evidence.'))


def check_candidate(file, proposal, hw=None):
    """Reverse leg checks static postconditions only, never grants approval."""
    if hw is None:
        hw, _ = isa.sealed_hw(isa.SPECS / 'hw/3x_mi50_gfx906.json')
    row, = proposal['kernels']
    parts = list(gate.parts_of(proposal)) + list(gate.parts_of(row))
    name = gate.identity(parts)
    k = gate.entry(file, name)
    bounds = gate.limits(parts, hw)
    spec = proposal['kernel_spec']
    threads = spec['threads_per_wg']
    m = gate.metrics(k, hw, threads, spec.get('dynamic_lds_bytes', 0))
    m['block_size'] = threads
    drift = []
    results = gate.compare(k, m, bounds, drift, reverse=True)
    key = bounds[3][0]['metric']
    actual = m[gate.LEVER[key]]
    return dict(name=name, metric=key, actual=float(actual) if isinstance(actual, Fraction) else actual,
                checks=dict(target=all(results)), drift_items=drift, passed=not drift)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hw', type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--hsaco', type=Path, action='append', help='repeat to lift an exact selection')
    src.add_argument('--hsaco-dir', type=Path)
    p.add_argument('--pattern', default='*', help='shell glob against .hsaco filenames')
    p.add_argument('--out', type=Path, help='default: stdout')
    p.add_argument('--workload', choices=WORKLOADS)
    p.add_argument('--threads-per-wg', type=int, help='override scenario when no required size')
    p.add_argument('--dynamic-lds-bytes', type=int, default=0)
    p.add_argument('--check-proposal', type=Path, help='check one proposal against a recompiled --hsaco')
    args = p.parse_args(argv)
    try:
        paths = args.hsaco or [f for f in args.hsaco_dir.glob('*.hsaco')
                               if f.is_file() and fnmatchcase(f.name, args.pattern)]
        if not paths:
            p.error('no matching .hsaco files')
        result = catalog(args.hw, paths, args.threads_per_wg, args.workload, args.dynamic_lds_bytes)
        if args.check_proposal:
            if len(paths) != 1:
                p.error('--check-proposal requires a single input')
            proposal = json.loads(args.check_proposal.read_bytes(), object_pairs_hook=isa.unique_map, parse_float=Decimal)
            result = check_candidate(result['files'][0], proposal)
        encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False, default=float) + '\n'
        if args.out:
            if args.out.resolve() in {f.resolve() for f in [args.hw, *paths]}:
                p.error('output would overwrite an input')
            args.out.write_text(encoded)
        else:
            sys.stdout.write(encoded)
        return 0 if result.get('passed', True) else 1
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, struct.error,
            ArithmeticError, subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
