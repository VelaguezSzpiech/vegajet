"""Convert measured raw decode data to ranked shapes and bounded task cards."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
from typing import Any

from vj_judge_shapes import iq_filter
from vj_opt_store import TAGS
from vj_pack_task import load_task, one_line, task_markdown

VM = 'ops/kernels/vj_universal_vm.hip'
VM_GEMV = 'ops/kernels/vj_universal_vm_gemv.hiph'
MOE = 'ops/kernels/vj_vm_moe_iq.hip'
TEXT_LIMIT = 24576
TOKEN = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.+-]{0,63}')
# Operator-family coverage, not a claim that the benchmark reproduces the captured shape.
VM_CASES = {
    'GemvQ8Dp4a': ('vj_vm_mla_block', 'gemv_q8'),
    'RmsF32': ('vj_vm_mla_block', 'rms_f32'),
    'QuantizeF32': ('vj_vm_ffn_block', 'quantize_f32'),
    'HcNorm': ('vj_vm_ffn_block', 'hc_norm'),
    'HcPost': ('vj_vm_ffn_block', 'hc_post_ind'),
}


def _key(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _uint(obj):
    return type(obj) is int and obj >= 0


def _us(obj):
    return type(obj) in (int, float) and math.isfinite(obj) and obj > 0


def _validated_samples(records, steps, tp, names):
    all_steps = {r.get('step'): r for r in steps if _uint(r.get('step'))}
    if len(all_steps) != len(steps):
        raise ValueError('m1_shape requires unique integer m1 step IDs')
    grouped = defaultdict(dict)
    for r in records:
        step, rank, launch, slot, opcode = (r.get(k) for k in ('step', 'rank', 'launch', 'slot', 'opcode'))
        kernel, dims, time, size = (r.get(k) for k in ('kernel', 'shape', 'time_us', 'bytes'))
        clock, dispatch = r.get('timing'), r.get('dispatch_us')
        if (not all(map(_uint, (step, rank, launch, slot, opcode))) or step not in all_steps or rank >= tp
                or not isinstance(kernel, str) or not TOKEN.fullmatch(kernel) or not isinstance(dims, dict)
                or not dims or len(dims) > 32 or 'bytes' not in r or 'time_us' not in r
                or (time is not None and not _us(time)) or clock not in (None, 'device_bucket')
                or (clock == 'device_bucket' and (not time or not all_steps[step].get('shape_sample')))
                or (dispatch is not None and (not _us(dispatch) or opcode != 0 or rank != 0 or slot != 0
                                              or not all_steps[step].get('shape_sample')))
                or (size is not None and not _uint(size))):
            raise ValueError('invalid m1_shape execution record')
        for k, v in dims.items():
            if (not TOKEN.fullmatch(k) or k in ('M', 'kernel', 'opcode') or
                    not (type(v) is bool or _uint(v) or isinstance(v, str) and TOKEN.fullmatch(v))):
                raise ValueError('invalid m1_shape descriptor field')
        addr = (launch, slot)
        samples = grouped[step, rank]
        if addr in samples:
            raise ValueError('duplicate m1_shape launch/slot')
        producers = r.get('producers', [])
        if not isinstance(producers, list) or any(not isinstance(p, list) or len(p) != 2 or
                not all(map(_uint, p)) or tuple(p) >= addr for p in producers):
            raise ValueError('invalid m1_shape producer address (must precede consumer)')
        shape = dict(M=1, opcode=names.get(opcode, f'op{opcode}') if opcode else 'Dispatch', kernel=kernel, **dims)
        samples[addr] = (_key(shape), time, size, list(map(tuple, producers)), dispatch)
    for (step, _), samples in grouped.items():
        if any(p not in samples for sample in samples.values() for p in sample[3]):
            raise ValueError('unobserved m1_shape producer address')
        if sum(sample[1] or 0 for sample in samples.values()) > all_steps[step]['gpu_us'] + .5:
            raise ValueError('m1_shape time partition exceeds step GPU time')
    for step, info in all_steps.items():
        if info.get('shape_sample') and (not info.get('sync') or any((step, r) not in grouped for r in range(tp))):
            raise ValueError('m1_shape diagnostic step requires serialized evidence from every rank')
    return grouped


def _row(shape, granularity, ms, wall, roof, **extra):
    return dict(shape=shape, granularity=granularity, measured_ms=ms, roofline_ms=roof,
                wasted_ms=max(0.0, ms - roof) if roof is not None else 0.0,
                wall_share=ms / wall, hbm_fraction=min(1.0, roof / ms) if roof is not None else None,
                spec=None, **extra)


def exact_shapes(records, steps, tp, bw, names):
    groups = _validated_samples(records, steps, tp, names)
    warm = steps[1:] if len(steps) >= 4 else steps
    # Benchmark evidence is distinct from the host wall time of serialized diagnostic steps.
    instrumented = [s for s in warm if s.get('shape_sample') and s.get('sync')]
    plain = [s for s in warm if not s.get('sync') and not s.get('focus')]
    sampled = [s for s in (instrumented or plain) if any((s['step'], r) in groups for r in range(tp))]
    if not sampled:
        return []
    by_shape = defaultdict(list)
    dispatches = defaultdict(list)
    chains = defaultdict(set)
    for step in sampled:
        measures = defaultdict(lambda: defaultdict(list))
        step_id = step['step']
        for r in range(tp):
            samples = groups.get((step_id, r), {})
            # Keep source-to-sink chains and distinguish real dependency edges from adjacency.
            paths = {}
            for addr, (key, time, size, parents, dispatch) in sorted(samples.items()):
                measures[key][r].append((time, size))
                if dispatch is not None:
                    dispatches[key].append(dispatch)
                path = max((paths[p] for p in parents), key=lambda p: (len(p), p), default=()) + (key,)
                paths[addr] = path
                if len(path) >= 2:
                    # Also retain fan-in edges not represented by the single longest path.
                    for p in parents:
                        if paths[p] + (key,) != path:
                            chains[key].add((paths[p][-1], key))
                    chains[key].add(path[-8:])
        for key, ranks in measures.items():
            if any(t is None for vals in ranks.values() for t, _ in vals):
                by_shape[key].append((None, None))
                continue
            time = max(sum(t for t, _ in vals) for vals in ranks.values()) / 1000
            roof = [sum(b for _, b in vals) / (bw[r] * 1e6) for r, vals in ranks.items()
                    if bw[r] and all(b is not None for _, b in vals)]
            by_shape[key].append((time, max(roof) if len(roof) == len(ranks) else None))
    wall_rows = plain if instrumented else sampled
    wall = mean(s['wall_us'] for s in wall_rows) / 1000 if wall_rows else None
    rows = []
    for key, samples in by_shape.items():
        complete = all(t is not None for t, _ in samples)
        ms = sum(t for t, _ in samples) / len(sampled) if complete else None
        roof = (sum(b for _, b in samples) / len(sampled)
                if complete and all(b is not None for _, b in samples) else None)
        links = []
        for chain in sorted(chains[key], key=lambda c: (-len(c), c))[:8]:
            parsed = [json.loads(k) for k in chain]
            links.append(dict(opcodes=[x['opcode'] for x in parsed], kernels=[x['kernel'] for x in parsed]))
        shape = json.loads(key)
        granularity = 'launch' if shape['opcode'] == 'Dispatch' else 'descriptor'
        row: dict[str, Any]
        if ms is not None and wall and ms <= wall:
            row = _row(shape, granularity, ms, wall, roof, fusion_chains=links)
        else:
            row = dict(shape=shape, granularity=granularity, measured_ms=ms, roofline_ms=roof,
                       wasted_ms=0.0, wall_share=0.0, hbm_fraction=None, spec=None, fusion_chains=links)
        row.update(sample_steps=len(samples), warm_steps=len(sampled),
                   timing_basis='serialized_device_bucket' if instrumented else 'plain_device',
                   serialized_dispatch_us=mean(dispatches[key]) if dispatches[key] else None)
        rows.append(row)
    return rows


def aggregate_shapes(report, byte_model, bw):
    """Legacy evidence: join measured groups with the existing byte ledger, never invent dimensions."""
    wall = report['summary']['wall_step_ms']
    m1 = report['summary']['raw_m1']
    if not m1 or not wall:
        return []
    result = []
    for bucket in report.get('raw_m1_roofline', []):
        name, ms = bucket['bucket'], bucket['ms']
        kernels = bucket.get('plan_kernels', [])
        if name == 'outside':
            # Wall residual also includes queue gaps; only a measured, isolated standalone family is usable.
            kind = (m1.get('kinds_ms') or {}).get('vj_vm_moe_iq')
            if not kind or kernels != ['vj_vm_moe_iq']:
                continue
            ms = min(ms, kind[1])
        if not ms or ms > wall:
            continue
        size = bucket['rank_bytes']
        roof = (max(b / (c * 1e6) for b, c in zip(size, bw))
                if any(size) and len(byte_model) == len(bw) and all(bw) else None)
        result.append(_row(dict(M=1, bucket=name, opcodes=bucket['opcodes'], kernels=kernels),
                           'aggregate', ms, wall, roof, fusion_chains=[]))
    return result


def _coverage(row):
    shape = row['shape']
    if row['granularity'] == 'aggregate':
        kinds, kernels = shape['opcodes'], shape['kernels']
    else:
        kinds, kernels = [shape['opcode']], [shape['kernel']]
    # Ambiguous buckets are not attributed to an operator unless all opcodes map to one family.
    if kinds == ['LatentAttention'] and kernels == ['vj_vm_mla_block']:
        keys = ('heads', 'tokens', 'window', 'sinks', 'sel')
        layout = (shape.get('format'), shape.get('rank'), shape.get('rot'), shape.get('out_dim'))
        covered = layout == ('f16', 512, 64, 256) and tuple(
            shape.get(k) for k in (*keys, 'ratio')) in {
                (11, 73, 0, False, False, 1), (22, 73, 0, True, False, 1),
                (22, 600, 512, True, False, 1), (11, 300, 0, False, True, 4),
            }
        selector = {k: shape[k] for k in keys} if covered else None
        return 'latent_attn', VM, 'latent_attention', selector
    if kinds == ['GemvIqPacked'] and kernels and all(k == 'vj_vm_moe_iq' or
                                                     re.fullmatch(r'vj_vm_moe_iq_\d+', k) for k in kernels):
        return 'moe_iq', MOE, 'moe_iq', iq_filter(shape) if row['granularity'] == 'descriptor' else None
    if len(kinds) == 1 and kinds[0] in VM_CASES and VM_CASES[kinds[0]][0] in kernels:
        opcode = kinds[0]
        kernel, prefix = VM_CASES[opcode]
        rows, cols = shape.get('rows'), shape.get('cols')
        case = None
        flags = shape.get('flags', 0)
        if (opcode == 'GemvQ8Dp4a' and type(flags) is int and not flags & ((1 << 15) | (1 << 21) | (1 << 22))
                and (rows, cols) in {(4096, 3072), (1536, 3072), (3072, 4096)}):
            case = f'{prefix}_{rows}x{cols}'
        elif (opcode == 'RmsF32' and cols == 3072 and rows in (1, 4) and shape.get('weighted') is True
              and shape.get('canonical_q8_1') is True):
            case = f'{prefix}_q8_r{rows}'
        elif (opcode == 'QuantizeF32' and rows == 1 and cols in (3072, 1536) and shape.get('dequant') is True
              and shape.get('canonical_q8_1') is True):
            case = f'{prefix}_{cols}'
        elif rows == 4 and cols == 3072 and ((opcode == 'HcNorm' and shape.get('weighted') is True
                                             and type(flags) is int and not flags & (1 << 8)
                                             and shape.get('canonical_q8_1') is True) or
                                             (opcode == 'HcPost' and shape.get('independent') is True)):
            case = f'{prefix}{"_q8" if opcode == "HcNorm" else ""}_4x3072'
        return 'vm_ops', VM, None, dict(kernel=kernel, case=case) if case else None
    return None, None, None, None


def decorate(rows, limits, classes, functions, target):
    for row in rows:
        op, path, symbol, selector = _coverage(row)
        shape = row['shape']
        kernels = shape.get('kernels', [shape.get('kernel')])
        kinds = shape.get('opcodes', [shape.get('opcode')])
        # Read-only pointers for unsupported operations too, where a symbol is known.
        if path is None and kernels and all(k and k.startswith('vj_vm_') for k in kernels):
            path = VM
        points = ([target(f'{path}:{symbol}')] if symbol else
                  [target(f'{path}:{functions[k]}') for k in kinds if path and functions.get(k) not in
                   (None, 'reinterpret_cast', 'if')])
        if kinds == ['Dispatch'] and kernels[0].endswith('_straight'):
            points.append(target(f'ops/kernels/vj_vm_straight.hip:{kernels[0]}'))
        if kinds == ['GemvQ8Dp4a'] and path == VM:
            points.append(target(f'{VM_GEMV}:gemv_q8'))
        points = sorted(p for p in set(points) if p)
        boundaries = []
        for kernel in sorted(k for k in limits if any(k == f or k.startswith(f + '_') for f in kernels if f)):
            item = limits[kernel]
            flags = []
            left, vgprs, limit = (item.get(k) for k in ('l1i_headroom_bytes', 'vgpr_count', 'vgpr_limit'))
            if left is not None and left < 1024:
                flags.append('L1I_BOXED')
            if vgprs is not None and limit is not None and vgprs >= limit - 4:
                flags.append('VGPR_CAPPED')
            if flags:
                boundaries.append(dict(kernel=kernel, flags=flags, **item))
        row.update(op=op, targets=points, tier1_filter=selector, split_boundaries=boundaries)
        gating = [classes[k][1] or {'stream': 48, 'tiled': 64}.get(classes[k][0], 64)
                  for k in classes if any(k == f or k.startswith(f + '_') for f in kernels if f)]
        row['ceilings'] = dict(text_bytes=TEXT_LIMIT - 1, vgpr=min(gating) if gating else None)
    return sorted(rows, key=lambda x: (-x['wasted_ms'], -x['wall_share'], _key(x['shape'])))


def emit_specs(rows, tp, destination, manifest, root):
    destination.mkdir(parents=True, exist_ok=True)
    for row in rows:
        op, points = row['op'], row['targets']
        if not (op and points and row['wasted_ms'] > 0):
            continue
        shape = row['shape']
        stable = hashlib.sha256(_key([tp, shape]).encode()).hexdigest()[:16]
        ident = f'auto_{op}_{stable}'
        paths = sorted({point.split(':', 1)[0] for point in points[:3]})
        vgpr = row['ceilings']['vgpr']
        tags = {t for b in row['split_boundaries'] for t in b['flags']}
        tags.add({'vm_ops': 'GEMV_STREAM' if 'Gemv' in _key(shape) else 'HC_EPILOGUE',
                  'latent_attn': 'ATTN_MIXER', 'moe_iq': 'LAUNCH_BOUND'}[op])
        if row['hbm_fraction'] >= .85:
            tags.add('HBM_BOUND')
        mode = 'descriptor' if row['granularity'] == 'descriptor' else 'aggregate (not exact shape timing)'
        layout = [f'Target {p}.' for p in points[:3]]
        if row['fusion_chains']:
            chain = ' -> '.join(row['fusion_chains'][0]['opcodes'])
            layout += [one_line(f'Observed dependency: {chain}.', 120)]
            layout += ['Check the observed producer/consumer dependency; prove intermediate reuse before fusing.']
        if row['split_boundaries']:
            boundary = row['split_boundaries'][0]
            layout += [one_line(f"{boundary['kernel']}: {', '.join(boundary['flags'])}.", 120)]
            layout += ['L1I/VGPR headroom is tight: consider a split instead of growing the enclosing kernel.']
        judge: dict[str, str | bool | int | list[str]] = dict(op=op, op_gpu=True, tp=tp)
        selector = row['tier1_filter']
        if selector:
            flag = ','.join(f'{k}={_key(v) if not isinstance(v, str) else v}' for k, v in sorted(selector.items()))
            judge['op_arg'] = ['--shape=' + flag]
            layout += [f'Tier 1 {op} uses the matching bench case; Tier 3 grades the original workload.']
        else:
            layout += [f'Tier 1 {op} checks the operator family only; Tier 3 grades the original workload.']
        if row['granularity'] == 'descriptor':
            layout += [one_line(f'Executed {k}={v}.', 120) for k, v in shape.items()
                       if k not in ('M', 'kernel', 'opcode')][:6]
        card = dict(id=ident, allowed_files=paths, tier=3, stall_tags=sorted(tags & TAGS), layout=layout,
                    objective=(f"Reduce raw M=1 {shape.get('opcode', shape.get('bucket'))} time on the captured workload. "
                               f"{mode} evidence: {row['measured_ms']:.4g} ms observed, "
                               f"{row['wasted_ms']:.4g} ms above the HBM floor. Recover half the gap without parity drift."),
                    metric='ms/emitted token',
                    ceiling=row['measured_ms'] / row['wall_share'] - row['wasted_ms'] / 2,
                    stop=['Require bit-exact token parity and no private/SGPR spills or LDS-direct dword loads.',
                          f'Keep .text below {TEXT_LIMIT:,} B and honor the manifest VGPR limit' +
                          (f' ({vgpr} for this scope).' if vgpr else '.'),
                          'Keep the original prompt, TP, context, and quantization; never branch on model name.'],
                    judge=judge)
        filename = f'{ident}.json'
        spec = destination / filename
        spec.write_text(json.dumps(card, indent=2, allow_nan=False) + '\n')
        # Prove this is a real task card; remove a freshly written invalid card rather than advertise it.
        try:
            task_markdown(load_task(spec, root), destination / '.pack-validation', root / 'docs/kb/DEAD_ENDS_SEED.md')
        except (ValueError, OSError):
            spec.unlink()
            raise
        row['spec'] = filename
    manifest.write_text(json.dumps(dict(schema='vegajet.xray.shapes.v1', shapes=rows),
                                   indent=2, allow_nan=False) + '\n')
