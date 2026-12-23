#!/usr/bin/env python3
"""Offline gfx906 compiler postconditions. This is not a timing or semantic proof."""
import argparse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
import json
from math import prod
import operator
from pathlib import Path
import struct
import subprocess
import sys

if __package__:
    from . import gfx906 as isa
else:
    import gfx906 as isa

require = isa.require
occupancy = isa.occupancy
unpack_metadata = isa.unpack_metadata


def count_isa(disassembly, start, length):
    ins = isa.decode(disassembly)
    code = b''.join(raw for pc, (_, _, raw) in ins.items() if start <= pc < start+length)
    require(len(code) == length, 'incomplete ISA')
    c, hist = isa.instruction_mix(ins, start, code)
    return counters(c, hist)


def counters(c, hist):
    xw = isa.ratio(c)
    return dict(barriers=c['s_barrier'], vm_waits=c['s_waitcnt_vmcnt0'], lgkm_waits=c['s_waitcnt_lgkmcnt0'],
                s_waitcnt_vmcnt0=c['s_waitcnt_vmcnt0'], s_waitcnt_lgkmcnt0=c['s_waitcnt_lgkmcnt0'],
                vmem_x4_loads=c['vmem_x4_loads'], buffer_load_dwordx4=hist.get('buffer_load_dwordx4', 0),
                x4_per_wait=xw, x4_per_wait_exact=str(xw) if xw is not None else None,
                flat_load=sum(n for op,n in hist.items() if op.startswith('flat_load_')),
                max_ds_offset=c['max_ds_offset'], max_ds_end=c['max_ds_end'],
                s_bfe_i64=c['hazards']['s_bfe_i64'], v_mul_lo_u32=c['hazards']['v_mul_lo_u32'])


def metrics(k, hw, threads=None, dynamic=0):
    m = {key: value for key, value in k.items() if key not in
         ('instruction_mix', 'opcode_histogram', 'math_ir', 'reconfiguration_proposals')}
    m.update(counters(k['instruction_mix'], k['opcode_histogram']))
    m['kernel'] = k['name']
    req = k['required_workgroup_size']
    host = isa.HOST_WG.get(k['name'])
    threads = threads or (prod(req) if req else host) or min(256, k['max_flat_workgroup_size'])
    wg = isa.residency(hw, k['allocated_vgpr'], k['allocated_sgpr'], k['lds_bytes'], threads, dynamic)
    m.update(wg_scenario=wg, waves_per_cu=wg['waves_per_cu'],
             waves_per_simd=Fraction(wg['waves_per_cu'], hw['isa_constants']['simd_per_cu']))
    return m


def diff(candidate, baseline):
    deltas = {}
    for key, field in [('vgpr', 'vgpr_count'), ('waves', 'waves_per_simd'), ('text_bytes', 'text_bytes'),
                       ('barriers', 'barriers'), ('vm_waits', 'vm_waits'), ('lgkm_waits', 'lgkm_waits'),
                       ('x4_per_wait', 'x4_per_wait')]:
        a, b = candidate[field], baseline[field]
        deltas['delta_' + key] = a - b if a is not None and b is not None else None
    ratio = deltas['delta_x4_per_wait']
    deltas['delta_x4_per_wait_exact'] = None if ratio is None else str(ratio)
    return deltas


# Legacy unprefixed resource bounds are caps; ABI and launch fields are exact.
UPPER = {
    'vgpr_count': ('vgpr',), 'sgpr_count': ('sgpr',), 'lds_bytes': (), 'text_bytes': (),
    'symbol_bytes': (), 'text_section_bytes': (),
    'scratch_bytes': ('private_segment_fixed_size', 'spills'), 'vgpr_spill_count': (), 'sgpr_spill_count': (),
    'barriers': ('s_barrier', 'barrier_count', 's_barrier_count'),
    'vm_waits': ('s_waitcnt_vmcnt0', 'vmcnt0_waits', 's_waitcnt_vmcnt0_count'),
    'lgkm_waits': ('s_waitcnt_lgkmcnt0', 'lgkmcnt0_waits', 's_waitcnt_lgkmcnt0_count'),
    's_bfe_i64': ('s_bfe_i64_count',), 'flat_load': ('flat_load_count',), 'v_mul_lo_u32': ('v_mul_lo_u32_count',)
}
LOWER = {'waves_per_simd': ('waves',), 'waves_per_cu': (), 'x4_per_wait': (), 'vmem_x4_loads': ('x4_loads',),
         'buffer_load_dwordx4': ('buffer_load_dwordx4_count',)}
EQUAL = {'dispatches': ('expected_dispatches', 'proposed_launches'), 'grid': ('expected_grid', 'grid_wgs'),
         'block_size': ('threads_per_wg',), 'wavefront_size': (), 'kernarg_bytes': ('kernarg_segment_size',),
         'hidden_block_count_x_offset': ('hidden_x_offset',), 'kernarg_align': ()}


def aliases(fields, prefix):
    return {spelling: field for field, names in fields.items() for name in (field, *names)
            for spelling in (name, prefix + name)}


CAPS, FLOORS, MATCHES = aliases(UPPER, 'max_'), aliases(LOWER, 'min_'), aliases(EQUAL, '')
LEVER = {'s_barrier': 'barriers', 's_waitcnt_vmcnt0': 'vm_waits', 's_waitcnt_lgkmcnt0': 'lgkm_waits',
         **{k: k for k in ('barriers', 'vm_waits', 'lgkm_waits', 'lds_bytes', 'vgpr_count', 'text_bytes',
                            'symbol_bytes', 'text_section_bytes', 'x4_per_wait')}}
OPS = {'<=': operator.le, '>=': operator.ge, '==': operator.eq, '<': operator.lt, '>': operator.gt}
AUX = {'min_x4_loads': 'vmem_x4_loads', 'target_x4_per_wait': 'x4_per_wait',
       'target_waves_per_simd': 'waves_per_simd', 'target_waves_per_cu': 'waves_per_cu'}
OTHER = set('''id title description workload scope schema_version verdict name kernel_symbol category bytes_read
bytes_write flops notes est_us delta_ms grid_before expected_step_ms_delta expected_accepted accepted
target_tok_s min_speedup expected_dispatch_delta dispatch_delta delta_launches max_dispatch_delta
wg_source requires_lds_relayout baseline_sha256 hw_sha256 hsaco_sha256 grid_tolerance_pct dynamic_lds_bytes
M row_bytes extra_vram_bytes uses_dynamic_stack active_wgs hbm_bytes ops_dp4a flops_fp16 flops_fp32
bar0_bytes bar0_syncs ram_proposal'''.split())
NESTED = {'claims', 'code_constraints', 'spec', 'kernel_spec', 'hazards', 'abi'}


def parts_of(obj):
    require(type(obj) is dict, 'expected compiler constraint object')
    yield obj
    for key in sorted(NESTED & obj.keys()):
        part = obj[key]
        if key == 'abi':
            require(set(part) <= {'kernarg_bytes', 'kernarg_segment_size', 'hidden_block_count_x_offset',
                                  'hidden_x_offset', 'kernarg_align', 'kernarg_layout'}, 'unsupported ABI field')
        yield from parts_of(part)


def identity(parts):
    names = [p[key] for p in parts for key in ('kernel_symbol', 'name') if key in p]
    require(names and all(isinstance(n, str) and n and n == names[0] for n in names),
            'missing or conflicting exact kernel symbol')
    return names[0]


def number(metric, v):
    if metric == 'hidden_block_count_x_offset' and v is None:
        return None
    if metric in ('x4_per_wait', 'waves_per_simd') and type(v) in (str, Decimal, float):
        v = Fraction(str(v))
    require(type(v) in (int, Fraction) and v >= 0, f'invalid {metric}')
    return v


def limits(parts, hw):
    a = hw['isa_constants']
    high = {'scratch_bytes': 0, 'vgpr_spill_count': 0, 'sgpr_spill_count': 0, 's_bfe_i64': 0,
            'text_section_bytes': max(65536, a['l1i_bytes_per_cu']), 'lds_bytes': a['lds_bytes_per_cu']}
    low = {'waves_per_cu': 1}
    exact = {'wavefront_size': a['wavefront_size']}
    levers, deltas, delta_limits = [], set(), []
    found = False
    for p in parts:
        for key, value in p.items():
            if key == 'lever':
                levers.extend(value if isinstance(value, list) else [value])
                require(value, 'empty lever')
            elif key in ('expected_dispatch_delta', 'dispatch_delta', 'delta_launches', 'max_dispatch_delta'):
                require(type(value) is int, 'invalid dispatch delta')
                if key == 'max_dispatch_delta':
                    delta_limits.append(value)
                else:
                    deltas.add(value)
            elif key == 'grid_tolerance_pct':
                require(value == 0, 'grid must be exact')
            elif key in CAPS or key in FLOORS or key in MATCHES or key == 'kernarg_layout':
                metric = CAPS.get(key) or FLOORS.get(key) or MATCHES.get(key, key)
                v = value if key == 'kernarg_layout' else number(metric, value)
                found = True
                if key in CAPS:
                    high[metric] = min(high.get(metric, v), v)
                elif key in FLOORS:
                    low[metric] = max(low.get(metric, v), v)
                else:
                    require(exact.get(metric, v) == v, f'conflicting {metric}')
                    exact[metric] = v
            else:
                require(key in OTHER | NESTED | {'kernels'}, f'unsupported constraint {key}')
    require(found or levers, 'proposal contains no compiler or dispatch constraints')
    require(len(deltas) <= 1 and (not delta_limits or deltas and next(iter(deltas)) <= min(delta_limits)),
            'missing, conflicting or excessive dispatch delta')
    if deltas and next(iter(deltas)):
        require('dispatches' in exact and 'grid' in exact, 'dispatch delta requires absolute launch contract')
    for key in ('block_size', 'dispatches', 'grid'):
        require(exact.get(key, 1) > 0, f'invalid {key}')
    return high, low, exact, levers


def check(drift, metric, actual, op, expected, **extra):
    if (actual is None or expected is None):
        passed = op == '==' and expected is actual
    else:
        passed = OPS[op](actual, expected)
    if not passed:
        item = dict(metric=metric, op=op, expected=expected, actual=actual, **extra)
        if isinstance(expected, Fraction):
            item['expected_exact'] = str(expected)
        drift.append(item)
    return passed


def check_lever(lever, m, drift, baseline=None, require_baseline=False):
    require(type(lever) is dict and set(lever) <= {'metric','before','op','target'} | AUX.keys(),
            'unsupported lever field')
    key, op = lever['metric'], lever['op']
    require(key in LEVER and op in OPS, f'unsupported lever: {key} {op}')
    metric = LEVER[key]
    target = number(metric, lever['target'])
    passed = check(drift, key, m[metric], op, target, source='lever')
    if 'before' in lever:
        before = number(metric, lever['before'])
        require(not OPS[op](before, target), 'lever already satisfied at declared baseline')
        if baseline is not None or require_baseline:
            check(drift, 'before.'+key, baseline and baseline[metric], '==', before)
    for field, aux in AUX.items():
        if field in lever:
            check(drift, aux, m[aux], '>=', number(aux, lever[field]), source='lever')
    if metric == 'lds_bytes' and op in ('<=', '<', '=='):
        check(drift, 'max_ds_end', m['max_ds_end'], '<=', target, source='lever')
    return passed


def compare(k, m, bounds, drift, baseline=None, reverse=False):
    high, low, exact, levers = bounds
    for op, constraints in [('<=', high), ('>=', low), ('==', exact)]:
        for metric, expected in sorted(constraints.items()):
            check(drift, metric, m.get(metric), op, expected)
    for field in isa.missing_drains(k['instruction_mix']):
        check(drift, field, m[field], '>=', 1, source='drain')
    check(drift, 'max_ds_end', m['max_ds_end'], '<=', m['lds_bytes'] + m['wg_scenario']['dynamic_lds_bytes'])
    threads = m['wg_scenario']['threads_per_wg']
    check(drift, 'max_flat_workgroup_size', m['max_flat_workgroup_size'], '>=', threads)
    req = m['required_workgroup_size']
    if req:
        check(drift, 'required_workgroup_size', [threads, 1, 1], '==', req)
    if m['name'] in isa.HOST_WG:
        check(drift, 'host_block_size', threads, '==', isa.HOST_WG[m['name']])
    if baseline:
        for key in ('kernarg_bytes', 'kernarg_align', 'kernarg_layout', 'hidden_block_count_x_offset'):
            check(drift, key, m[key], '==', baseline[key], source='baseline')
        for key in ('vm_waits', 'lgkm_waits'):
            if baseline[key]:
                check(drift, key, m[key], '>=', 1, source='baseline')
        # A baseline is a contract, not just an informational diff. Only an
        # explicit bound can authorize a resource regression. Never infer that
        # deleting synchronization is safe from an improved ratio.
        for key in ('vgpr_count', 'sgpr_count', 'symbol_bytes'):
            if key not in high and not (key == 'symbol_bytes' and 'text_bytes' in high):
                check(drift, key, m[key], '<=', baseline[key], source='baseline')
        check(drift, 'lds_bytes', m['lds_bytes'], '<=', baseline['lds_bytes'], source='baseline')
        check(drift, 'waves_per_cu', m['waves_per_cu'], '>=', baseline['waves_per_cu'], source='baseline')
        if baseline['x4_per_wait'] is not None and 'x4_per_wait' not in low:
            check(drift, 'x4_per_wait', m['x4_per_wait'], '>=', baseline['x4_per_wait'], source='baseline')
        declared = {LEVER[l['metric']] for l in levers}
        for key in ('barriers', 'vm_waits', 'lgkm_waits'):
            if key not in declared:
                check(drift, key, m[key], '==', baseline[key], source='baseline')
    return [check_lever(l, m, drift, baseline, not reverse) for l in levers]


def entry(obj, name):
    k = next((k for k in obj['kernels'] if k['name'] == name), None)
    require(k, f'exact symbol {name!r} absent from {obj.get("hsaco", "object")}')
    return k


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def verify_receipt(raw, receipt, hw):
    """Recompute the proof over the exact submitted proposal; don't trust a pasted verdict."""
    cli = Path(__file__).resolve().parents[1] / 'vj-math'
    command = [sys.executable, '-B', cli, 'prove', '--hw', hw['spec_id'],
               '--model', 'ds41_giga_fitq_tp3', '--proposal', '-']
    run = subprocess.run(command, input=raw, capture_output=True, timeout=60)
    fresh = json.loads(run.stdout, object_pairs_hook=isa.unique_map)
    require(run.returncode == 0 and fresh['verdict'] == 'PROVED' and fresh['lock_verified'] is True,
            'proposal not approved by local sealed prover')
    if receipt is not None:
        require(json.dumps(receipt, sort_keys=True) == json.dumps(fresh, sort_keys=True),
                'receipt does not match recomputed proof and proposal digest')
    require(fresh['proof']['metrics']['gain_pct'] > 0, 'nonpositive gain is not an approval')
    return fresh['proposal_sha256']


def verify_ram(embedded):
    """RAM-offload models have no measured_v1 baseline: recompute their own proof with ram-prove."""
    require(type(embedded) is dict and set(embedded) == {'model', 'proposal'} and
            isinstance(embedded['model'], str) and type(embedded['proposal']) is dict,
            'ram_proposal needs exactly model and proposal')
    raw = json.dumps(embedded['proposal'], default=float).encode()
    cli = Path(__file__).resolve().parents[1] / 'vj-math'
    run = subprocess.run([sys.executable, '-B', cli, 'ram-prove', '--model', embedded['model'], '--proposal', '-'],
                         input=raw, capture_output=True, timeout=60)
    fresh = json.loads(run.stdout, object_pairs_hook=isa.unique_map)
    require(run.returncode == 0 and fresh['verdict'] == 'PROVED' and fresh['lock_verified'] is True,
            'RAM proposal not approved by local sealed prover')
    require(fresh['gain_us'] > 0, 'nonpositive gain is not an approval')
    return sha256(raw).hexdigest()


def gate(args):
    raw = args.proposal.read_bytes()
    p = json.loads(raw, parse_float=Decimal, object_pairs_hook=isa.unique_map,
                   parse_constant=lambda v: require(False, f'invalid number {v}'))
    require(type(p) is dict, 'expected a proposal object')
    drift = []
    result = dict(drift_items=drift, scope='static compiler postconditions only', promotion_authorized=False,
                  proposal_sha256=sha256(raw).hexdigest())
    # Missing verdict is always drift. Still evaluate static hypotheses to explain
    # *which* postconditions failed. Explicit disproof stops before opening ELF.
    if p.get('verdict') == 'DISPROVED':
        check(drift, 'verdict', p['verdict'], '==', 'PROVED')
        return result
    receipt = None
    if args.proof:
        receipt = json.loads(args.proof.read_bytes(), object_pairs_hook=isa.unique_map)
        check(drift, 'proof.verdict', receipt.get('verdict'), '==', 'PROVED')
        if receipt.get('verdict') == 'DISPROVED':
            return result
    if not args.proof or 'verdict' in p:
        check(drift, 'verdict', p.get('verdict'), '==', 'PROVED')
    ram = p.get('ram_proposal')
    require(ram is None or args.proof is None and not {'id', 'workload'} & p.keys(),
            'give either a RAM proposal or a full proof')
    full = args.proof is not None or 'id' in p or 'workload' in p or ram is not None
    result['proof_source'] = 'unverified' if full else 'explicit static contract only'
    hw, digest = isa.sealed_hw(args.hw)
    result['hw_sha256'] = digest
    require(not args.baseline_kernel or args.baseline_hsaco, '--baseline-kernel needs --baseline-hsaco')
    rows = p.get('kernels', [{}])
    require(type(rows) is list and rows and all(type(r) is dict for r in rows), 'invalid kernel list')
    shared = list(parts_of(p))
    obj = isa.snapshot(args.hsaco)
    result['hsaco_sha256'] = obj['sha256']
    plans = {}
    for row in rows:
        parts = shared + list(parts_of(row))
        require(all('kernels' not in nested and 'verdict' not in nested for nested in parts[1:]),
                'nested kernel list or verdict')
        if not any({'name','kernel_symbol'} & part.keys() for part in parts) and len(rows) == 1:
            # Unbound single-entry controls may still receive diagnostic counts;
            # no filename or CLI selector can authorize verification.
            drift.append(dict(metric='kernel_symbol', error='proposal does not bind an exact entry'))
            name = args.kernel or (obj['kernels'][0]['name'] if len(obj['kernels']) == 1 else None)
            require(name, 'ambiguous unbound proposal')
        else:
            name = identity(parts)
        require(name not in plans, 'duplicate proposed entry')
        plans[name] = parts
    require(args.kernel is None or args.kernel in plans, 'selector conflicts with proposal symbol')
    require(args.baseline_kernel is None or set(plans) == {args.baseline_kernel}, 'baseline symbol conflict')
    baseline = isa.snapshot(args.baseline_hsaco) if args.baseline_hsaco else None
    if baseline:
        result['baseline_sha256'] = baseline['sha256']
    reports = {}
    for name, parts in plans.items():
        begin = len(drift)
        k = entry(obj, name)
        bounds = limits(parts, hw)
        high, low, exact, levers = bounds
        for part in parts:
            for key in ('hw_sha256', 'hsaco_sha256', 'baseline_sha256'):
                if key in part:
                    require(isinstance(part[key], str) and len(part[key]) == 64, f'invalid {key}')
                    check(drift, key, result.get(key), '==', part[key])
        threads = args.actual_block or exact.get('block_size')
        dynamic = {number('dynamic_lds_bytes', part['dynamic_lds_bytes']) for part in parts if 'dynamic_lds_bytes' in part}
        require(len(dynamic) <= 1, 'conflicting dynamic LDS')
        dyn = next(iter(dynamic), 0)
        m = metrics(k, hw, threads, dyn)
        for field, value in [('dispatches', args.actual_dispatches), ('grid', args.actual_grid),
                             ('block_size', args.actual_block)]:
            if value is not None:
                require(value > 0 and field in exact, f'unpaired or invalid actual {field}')
                m[field] = value
        report = dict(actual=m, limits=dict(max=high, min=low, exact=exact))
        base = None
        if baseline:
            base = metrics(entry(baseline, name), hw, threads, dyn)
            report.update(baseline=base, isa_diff=diff(m, base))
            if levers or baseline['sha256'] != obj['sha256']:
                if not any('baseline_sha256' in part for part in parts):
                    check(drift, 'baseline_sha256', None, '==', baseline['sha256'])
                if any(m[key] != base[key] for key in ('barriers', 'vm_waits', 'lgkm_waits')):
                    check(drift, 'proof_bound_sync_change', full and 'hsaco_sha256' in p, '==', True)
        compare(k, m, bounds, drift, base)
        if full and not drift:
            # Never interpret a partial resource check as proof of the launch plan.
            require({'grid', 'dispatches', 'block_size'} <= exact.keys(), 'missing absolute launch plan')
            require('hw_sha256' in p and 'hsaco_sha256' in p, 'full proof requires HW and ELF pins')
        if len(plans) > 1:
            for item in drift[begin:]:
                item['kernel'] = name
        reports[name] = report
    if full and not drift:
        result['canonical_proposal_sha256'] = verify_ram(ram) if ram is not None else verify_receipt(raw, receipt, hw)
        result['proof_source'] = 'recomputed'
    if len(reports) > 1:
        result['entries'] = reports
    result.update(reports[args.kernel or next(iter(plans))])
    return result


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False)
    for name in ('hw', 'proposal', 'hsaco'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--proof', type=Path, help='explicit iron-rule prove receipt; recomputed for full proposals')
    parser.add_argument('--baseline-hsaco', type=Path)
    parser.add_argument('--kernel', help='display this exact entry; all proposal rows are verified')
    parser.add_argument('--baseline-kernel')
    parser.add_argument('--actual-dispatches', type=int)
    parser.add_argument('--actual-grid', type=int)
    parser.add_argument('--actual-block', type=int, help='observed 1-D block size')
    try:
        args = parser.parse_args(argv)
    except ValueError as exc:
        print(json.dumps(dict(verdict='USAGE_ERROR', error=str(exc)), sort_keys=True, separators=(',', ':')))
        return 1
    try:
        report = gate(args)
        report['verdict'] = 'COMPILER_DRIFT' if report['drift_items'] else 'VERIFIED_1TO1'
        output = json.dumps(report, sort_keys=True, separators=(',', ':'), default=float, allow_nan=False)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, struct.error, InvalidOperation,
            subprocess.SubprocessError, RecursionError, ArithmeticError) as exc:
        report = dict(verdict='COMPILER_DRIFT', drift_items=[dict(metric='contract', error=str(exc))])
        output = json.dumps(report, sort_keys=True, separators=(',', ':'))
    print(output)
    return 2 if report['drift_items'] else 0


if __name__ == '__main__':
    sys.exit(main())
