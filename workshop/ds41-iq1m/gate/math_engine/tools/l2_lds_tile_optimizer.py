#!/usr/bin/env python3
"""Offline MI50 tile search. All sizes are bytes unless explicitly labeled.

Capacity, not cache hits, is provable. The L2 model assumes aligned array bases,
one common K iteration and a contiguous window of resident workgroups. The
catalog supplies resource counts, not dataflow or addresses; scenario choices
are explicit below. No kernel compilation or device queries.
"""
import argparse
import hashlib
import json
from functools import lru_cache
from math import ceil, gcd
from pathlib import Path

SPECS = Path('/srv/dev-bulk/vj-ds41-swarm/math_engine/specs')
HW = SPECS / 'hw/3x_mi50_gfx906.json'
MODEL = SPECS / 'models/ds41_giga_fitq_tp3.json'
CATALOG = SPECS / 'baselines/lifted_w33_hot_catalog.json'
LOCK = {'hw': '75fa4ae276f7f487edbff6ae4d4e5c7dfdf9a1631dc6c4734904116069c51141',
        'model': '4df5b5c44d7921bd33dc25359479065b57ffe84841a8dcff29c1cad0f858d1c5',
        'catalog': '9e9a1c127a194fb0a447f6ca75fc0ecd760b23f182dd54464d080a6abf6be686'}
TARGETS = {'vj_ds41_fitq_w4_gu': (11264, 8192),
           'vj_verify_dense_v5_m12_q8': (13824, 10752),
           'vj_verify_dense_v5_m12_w4a8': (13824, 10752),
           'vj_ds41_fitq_down_h128_m': (13824, 12800),
           'vj_ds41_fitq_t3_gu_m': (12416, 10752)}
LDS, L2, CUS = 65536, 4194304, 60


def ceildiv(n, d):
    return (n + d - 1) // d


def up(n, d):
    return ceildiv(n, d) * d


def positive(*values):
    if any(type(x) is not int or x <= 0 for x in values):
        raise ValueError('expected positive integers')


def load(path, kind):
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if kind in LOCK and digest != LOCK[kind]:
        raise ValueError(f'{kind} SHA-256 lock mismatch')
    return json.loads(data), digest


def occupancy(lds_bytes, threads, vgpr, sgpr, table_cap=24):
    """Two distinct ceilings: physical register allocation and catalog tier."""
    positive(threads, vgpr, sgpr, table_cap)
    if not 0 <= lds_bytes <= LDS or threads > 1024 or vgpr > 256 or sgpr > 106:
        raise ValueError('invalid gfx906 resources')
    alloc = up(lds_bytes, 512)
    waves = ceildiv(threads, 64)
    regs = 4 * min(10, 256 // up(vgpr, 4), 800 // up(sgpr, 16))
    slots = min(16, LDS // alloc if alloc else 16)
    physical = min(slots, regs // waves)
    resident = min(physical, table_cap // waves)
    return dict(raw_bytes=lds_bytes, lds_bytes=alloc, waves_per_wg=waves,
                wgs_per_cu=resident, waves_per_cu=resident * waves,
                physical_waves_per_cu=physical * waves, cliff_40=physical * waves >= 40)


def solve_lds(k, hw):
    wg = k['math_ir']['wg_scenario']
    name, raw = k['name'], k['lds_bytes']
    vgpr = k['vgpr_count']
    tier = next(t['waves_per_cu'] for t in hw['vgpr_occupancy_table']
                if t['vgpr_min'] <= vgpr <= t['vgpr_max'])
    args = (wg['threads_per_wg'], vgpr, k['sgpr_count'], tier)
    before = occupancy(raw, *args)
    if (args[0] > k['max_flat_workgroup_size'] or before['waves_per_cu'] != wg['waves_per_cu']
            or before['waves_per_wg'] != wg['waves_per_wg']):
        raise ValueError(f'{name}: inconsistent WG scenario')
    # Largest allocation that reaches the next tier, skipping tiers below 16.
    # Once in band, prefer a one-WG gain over a more invasive rewrite.
    w = before['waves_per_wg']
    goal = max(ceildiv(16, w), before['wgs_per_cu'] + 1)
    peak = occupancy(0, *args)['wgs_per_cu']
    target = (LDS // goal // 512 * 512) if goal <= peak else None
    if target != wg['lds_target_bytes'] or (target is not None and
            (raw, target) != TARGETS.get(name)):
        raise ValueError(f'{name}: LDS threshold differs from catalog')
    planned = target if target is not None else before['lds_bytes']
    # The profile's 24-wave cap isn't an admission control. Use an actual LDS
    # reservation to exclude a 7th four-wave WG on low-VGPR kernels.
    if occupancy(planned, *args)['physical_waves_per_cu'] > 24:
        planned = (LDS // (24 // w + 1) // 512 + 1) * 512
    after = occupancy(planned, *args)
    if not 16 <= after['physical_waves_per_cu'] <= 24 or after['waves_per_cu'] < 16:
        raise ValueError(f'{name}: no safe occupancy')
    return dict(before=before, after=after, catalog_target_bytes=target,
                reserve_extra_bytes=max(0, planned - before['lds_bytes']),
                max_tier_wgs=peak, max_tier_lds_ceiling=LDS // peak // 512 * 512,
                gain_waves_per_cu=after['waves_per_cu'] - before['waves_per_cu'])


def bank_ways(rows, cols, elem_bytes, access='transposed', pad=0, shift=0, xor_unit=1):
    """Worst distinct dwords/bank per full aligned lane phase of a scalar tile read.

    Contiguous lane groups of 32 for <=4 B; 16/8 for 8/16 B elements in
    the 128-byte phase model. Subword requests to one dword broadcast.
    A transposed phase covers 32 (or 16/8) consecutive column-major tile
    elements lane -> (row = (start + lane) % rows, col = (start + lane) // rows)
    so lanes crossing multiple columns are evaluated together across all 32
    banks instead of resetting the histogram per column.
    XOR acts on units of xor_unit elements, preserving their low index bits.
    """
    positive(rows, cols, elem_bytes, xor_unit)
    if elem_bytes not in (1, 2, 4, 8, 16) or pad < 0 or shift < 0:
        raise ValueError('unsupported LDS layout')
    if access not in ('row-major', 'transposed', 'xor-swizzled'):
        raise ValueError('unknown access')
    pitch = cols + pad
    xor = access == 'xor-swizzled'
    if xor and (pitch % xor_unit or xor_unit & (xor_unit - 1)):
        raise ValueError('XOR unit must divide pitch and be a power of two')
    units = pitch // xor_unit
    mask = ((units & -units) - 1) * xor_unit
    words = max(1, elem_bytes // 4)
    lanes = 32 // words
    if access == 'row-major':
        # Contiguous aligned lane groups cover <=32 consecutive dwords.
        return 1
    total = rows * cols
    worst = 1
    # Plain transposed access is invariant to a uniform column shift once
    # the shift is a whole number of dwords, so repeated (row phase, dword
    # column phase) states need only be evaluated once. XOR is not additive
    # and always sweeps every aligned lane phase.
    align = 4 // elem_bytes if elem_bytes < 4 else 1
    seen_states = set()
    for start in range(0, total, lanes):
        state = (start % rows, (start // rows) % align)
        if not xor:
            if state in seen_states:
                continue
            seen_states.add(state)
        hits = {}
        seen = set()
        for lane in range(lanes):
            e = start + lane
            if e >= total:
                break
            col, row = divmod(e, rows)
            x = col ^ (((row >> shift) * xor_unit) & mask) if xor else col
            if xor and not 0 <= x < cols:
                raise ValueError('XOR swizzle maps outside tile')
            word = (row * pitch + x) * elem_bytes // 4
            for d in range(word, word + words):
                if d not in seen:
                    seen.add(d)
                    bank = d % 32
                    hits[bank] = hits.get(bank, 0) + 1
        if hits:
            worst = max(worst, max(hits.values()))
    return worst


@lru_cache(maxsize=2048)
def analyze_banks(rows, cols, elem_bytes, access='transposed', shift=0, xor_unit=1):
    """Compare plain pitch padding and zero-storage XOR alternatives.

    The reported padded_ways and fixed_ways are computed from the actual
    32-lane phase model. A pad or XOR layout is recommended only when its
    own computed way count is exactly one.
    """
    ways = bank_ways(rows, cols, elem_bytes, access, shift=shift, xor_unit=xor_unit)
    axis = 'row-major' if access == 'row-major' else 'transposed'
    period = 128 // gcd(elem_bytes, 128)
    padded_ways = bank_ways(rows, cols, elem_bytes, axis, pad=0)
    pad = 0 if padded_ways == 1 else None
    if pad is None:
        for p in range(1, period):
            w_padded = bank_ways(rows, cols, elem_bytes, axis, pad=p)
            if w_padded == 1:
                pad, padded_ways = p, w_padded
                break
    if pad is None:
        pad = 0
        padded_ways = bank_ways(rows, cols, elem_bytes, axis, pad=0)
    swizzle = None
    if axis == 'transposed':
        for unit in dict.fromkeys((1, max(1, 4 // elem_bytes))):
            units = cols // unit
            if cols % unit or units % 2:
                continue
            mask = (units & -units) - 1
            for s in range(rows.bit_length()):
                w = bank_ways(rows, cols, elem_bytes, 'xor-swizzled', shift=s, xor_unit=unit)
                if w == 1:
                    expr = f'((row >> {s}) & {mask})'
                    if unit > 1:
                        expr = f'({expr} * {unit})'
                    swizzle = dict(shift=s, unit_elements=unit, mask=mask,
                                   formula='col ^ ' + expr, ways=w)
                    break
            if swizzle:
                break
    use_xor = bool(pad and swizzle and swizzle['ways'] == 1 and ways != 1)
    use_pad = (not use_xor) and pad > 0 and padded_ways == 1
    recommended = 'xor' if use_xor else ('pad' if use_pad else 'plain')
    extra = 0 if recommended == 'xor' else (pad if recommended == 'pad' else 0)
    fixed_ways = (swizzle['ways'] if recommended == 'xor'
                  else padded_ways if recommended == 'pad' else ways)
    return dict(rows=rows, cols=cols, elem_bytes=elem_bytes, access=access,
                input_shift=shift, input_unit_elements=xor_unit,
                ways=ways, conflict_free=ways == 1, min_pad_cols=pad,
                padded_pitch_bytes=(cols + pad) * elem_bytes,
                padded_ways=padded_ways, xor=swizzle, recommended=recommended,
                layout_bytes=rows * (cols + extra) * elem_bytes,
                fixed_ways=fixed_ways)


def check_alignment(base=0, lane_stride=16, row_stride=1024, wave_stride=1024):
    """One full x4 wave and the invariants for every subsequent row/wave."""
    positive(lane_stride, row_stride, wave_stride)
    if base < 0:
        raise ValueError('negative address')
    result = dict(instruction='buffer_load_dwordx4', wave_bytes=1024,
                  base=base, lane_stride=lane_stride, row_stride=row_stride,
                  wave_stride=wave_stride, contiguous=lane_stride == 16,
                  required_lane_stride=16, vector_aligned=all(
                      v % 16 == 0 for v in (base, lane_stride, row_stride, wave_stride)))
    for line in (64, 128):
        touched = set()
        for i in range(64):
            a = base + lane_stride * i
            touched.update(range(a // line, (a + 15) // line + 1))
        result[f'line_{line}'] = dict(
            first_wave_lines=len(touched), ideal_lines=1024 // line,
            coalesced=lane_stride == 16 and (base | row_stride | wave_stride) % line == 0,
            base_offset_fix=(-base) % line, row_pad=(-row_stride) % line,
            wave_pad=(-wave_stride) % line)
    result['coalesced'] = result['line_128']['coalesced']
    return result


def panel_bounds(mt, nt, experts, window, fast, stripe):
    """Upper bounds for ANY contiguous window in a rectangular grid.

    M-fast: expert, m//S, n, m%S (outer to inner). A new M stripe can
    start after a single WG at the left edge, then every S*nt WGs. The
    N panel changes only every S WGs. Swap M/N for N-fast.
    """
    positive(mt, nt, experts, window, stripe)
    if fast not in ('M', 'N'):
        raise ValueError('unknown stripe order')
    x, y = (mt, nt) if fast == 'M' else (nt, mt)
    if x % stripe:
        raise ValueError('stripe must divide fast tile count')
    w = min(window, mt * nt * experts)
    a = min(w, x * experts, stripe * (1 + ceildiv(w - 1, stripe * y)))
    b = min(w, y * experts, 1 + ceildiv(w - 1, stripe))
    return (a, b) if fast == 'M' else (b, a)


def line_span(bits, pitch_bits=0):
    """Maximum footprint at offsets i*bits + j*pitch_bits from a line base.

    Residues form a subgroup of Z/1024 with largest member 1024-gcd.
    Including pitch covers compact, unpadded arrays and partial row tails.
    """
    return up(bits + 1024 - gcd(bits, pitch_bits, 1024), 1024) // 8


def choices(limit, cap):
    return sorted({min(limit, cap)} | {1 << i for i in range(min(limit, cap).bit_length())})


def solve_l2(M, N, K, bits, experts=1, *, cus=CUS, wgs=6, waves_per_wg=4,
             budget=L2, lds_bytes=10752, a_bits=8, panels=1, scale_group=None):
    """Finite striped search. M is the per-expert row envelope, N rank-local.

    Penalize worst-case intra-slab line traffic summed over resident cohorts,
    recharging panels after each cohort. No credit for fortuitous inter-cohort
    hits. C is charged once, no inter-WG output reuse. B streams via VGPRs.
    """
    positive(M, N, K, bits, experts, cus, wgs, waves_per_wg, budget, lds_bytes, a_bits, panels)
    if (wgs > 16 or waves_per_wg > 16 or not 16 <= wgs * waves_per_wg <= 24
            or wgs * up(lds_bytes, 512) > LDS):
        raise ValueError('unsafe occupancy or LDS budget')
    if bits > 32 or a_bits > 32 or (scale_group is not None and scale_group < 1):
        raise ValueError('unsupported storage width/group')
    capacity = cus * wgs
    best = None
    tried = 0
    for bm in choices(M, 32):
        mt = ceildiv(M, bm)
        for bn in choices(N, 128):
            nt = ceildiv(N, bn)
            grid = mt * nt * experts
            if grid < min(capacity, M * N * experts) or bm * bn * panels > 8 * 64 * waves_per_wg:
                continue
            w = min(grid, capacity)
            full, tail = divmod(grid, w)
            c = bm * line_span(bn * 32, N * 32)
            orders = []
            for fast, x in [('N', nt), ('M', mt)]:
                for s in choices(x, x):
                    if x % s:
                        continue
                    ab = panel_bounds(mt, nt, experts, w, fast, s)
                    rem = panel_bounds(mt, nt, experts, tail, fast, s) if tail else (0, 0)
                    orders.append((fast, s, *ab, *rem))
            for bk in sorted({min(K, b) for b in (32, 64, 128, 256, 512, 1024)}):
                layout = analyze_banks(bm, ceildiv(bk * a_bits, 32), 4)
                if layout['layout_bytes'] > lds_bytes:
                    continue
                a = bm * line_span(bk * a_bits, K * a_bits)
                # Separate compact panel scales (FP16), conservatively recharged
                # every slab, including a partial final quantization group.
                scales = line_span(16 * bn * ceildiv(bk, scale_group)) if scale_group else 0
                b = panels * (bn * line_span(bk * bits, K * bits) + scales)
                steps = ceildiv(K, bk)
                for fast, s, na, nb, ra, rb in orders:
                    tried += 1
                    peak = na * a + nb * b + w * c
                    if peak >= budget:
                        continue
                    traffic = ((full * na + ra) * a + (full * nb + rb) * b) * steps + grid * c
                    score = (traffic, grid, steps, peak, -bk, -bn, -bm, fast, s)
                    if best is None or score < best[0]:
                        best = (score, dict(BM=bm, BN=bn, BK=bk, grid=grid,
                            order=('expert,m//S,n,m%S' if fast == 'M' else 'expert,n//S,m,n%S'),
                            stripe=s, fast=fast, resident_window=w,
                            a_panels_bound=na, b_panels_bound=nb, a_panel_bytes=a,
                            b_panel_bytes=b, c_wg_bytes=c, peak_bytes=peak,
                            traffic_bound_bytes=traffic,
                            no_panel_reuse_bytes=grid * ((a + b) * steps + c),
                            lds_layout=layout,
                            other_lds_budget=lds_bytes - layout['layout_bytes']))
    if best is None:
        raise ValueError('no feasible tile within L2/LDS, parallelism and accumulator limits')
    result = best[1]
    result.update(kind='gemm', l2_bytes=budget, candidates_tested=tried,
                  headroom_bytes=budget - result['peak_bytes'])
    return result


def solve_stream(M, N, streams, wgs, budget=L2, cus=CUS):
    """Flat FP32 vector proxy for non-matrix stages, no fictitious K reuse."""
    positive(M, N, streams, wgs, budget, cus)
    candidates = []
    for bn in (256, 512, 1024, 2048, 4096):
        grid = M * ceildiv(N, bn)
        peak = min(cus * wgs, grid) * bn * 4 * streams
        if peak < budget:
            # Fill resident slots, then minimize tail waste and WG count.
            score = (-min(grid, cus * wgs), grid * bn, grid)
            candidates.append((score, bn, grid, peak))
    if not candidates:
        raise ValueError('no feasible stream tile')
    _, bn, grid, peak = min(candidates)
    return dict(kind='stream', BM=1, BN=bn, BK=1, order='row,n', stripe=1,
                grid=grid, resident_window=min(grid, cus * wgs), peak_bytes=peak,
                l2_bytes=budget, headroom_bytes=budget - peak, lds_layout=None)


def scenario(name, model):
    """Explicit workload hypotheses, not a reconstruction of compiled grids."""
    arch = model['architecture']
    d, topk = arch['d_model'], arch['n_expert_used']
    tp = model['serving_config']['tp']
    step = model['active_bytes_per_step']['M1' if 'raw_down' in name else 'M12']
    tokens = step['m_tokens']
    active = ceil(step['expected_unique_experts_per_layer_avg'])
    rows = ceildiv(tokens * topk, active)

    def pattern(suffix, cols=None):
        return next(p for p in model['patterns'] if not p['vision'] and not p['drafter']
                    and p['pattern'].endswith(suffix) and (cols is None or p['cols'] == cols))

    def matrix(source, m, n, k, bits, a_bits, group, e=1, panels=1, note=''):
        return dict(source=source['pattern'], assumption=note,
                    shape=dict(M=m, N=n, K=k, bits=bits, a_bits=a_bits,
                               scale_group=group, experts=e, panels=panels))

    if any(s in name for s in ('_gu_m', '_w4_gu', '_ep3_project')):
        p = pattern('.ffn.experts.N.wN.weight', d)
        ep = 'ep3' in name
        w4 = 'w4' in name
        return matrix(p, rows, p['rows'] if ep else ceildiv(p['rows'], tp), d,
                      4 if w4 else 3, 8, 32 if w4 else d,
                      ceildiv(active, tp) if ep else active, 2,
                      ('EP3 whole experts' if ep else 'TP3 split N') +
                      '; paired gate/up; ' + ('W4 what-if on T3 shape' if w4 else 'T3 row scales'))
    if 'down_h128' in name:
        width = pattern('.ffn.experts.N.wN.weight', d)['rows']
        p = pattern('.ffn.experts.N.wN.weight', width)
        return matrix(p, rows, p['rows'], ceildiv(width, tp), 3, 8, width, active,
                      note='TP3 split K; T3 row scales')
    if 'dense_v5' in name:
        q8 = name.endswith('_q8')
        p = pattern('.attn.wq_a.weight' if q8 else '.attn.wq_b.weight')
        return matrix(p, tokens, ceildiv(p['rows'], p['tp_shard']), p['cols'],
                      8 if q8 else 4, 4 if name.endswith('a4') else 8, 32,
                      note='representative dense projection; Q8 proxy for FP8 or Q4 split N')
    if 'wob_ar' in name:
        p = pattern('.attn.wo_b.weight')
        return matrix(p, int(name.rsplit('_m', 1)[1]), p['rows'],
                      up(ceildiv(p['cols'], tp), p['group']), 4, 8, p['group'],
                      note='largest group-aligned TP3 K shard; projection only, excludes AR')
    if any(s in name for s in ('_bridge', '_pack', '_act', '_combine', '_ar_post', '_trunk_')):
        routed = 'fitq' in name and 'combine' not in name
        streams = topk + 1 if 'combine' in name else (tp + 1 if 'ar_post' in name else 2)
        return dict(source='architecture.d_model', assumption='local FP32 stream proxy only',
                    shape=dict(M=tokens * (topk if routed else 1), N=d, streams=streams))
    raise ValueError(f'no scenario for {name}')


def global_plan(shape, tile):
    if tile['kind'] == 'stream':
        stride, slab = shape['N'] * 4, tile['BN'] * 4
    else:
        stride = ceildiv(shape['K'] * shape['bits'], 8)
        slab = ceildiv(tile['BK'] * shape['bits'], 8)
    # Distinguish an aligned payload from having enough logical data to read.
    # A full x4 wave must not cross a row/slab boundary without bounds checks.
    check = check_alignment(row_stride=stride)
    check.update(payload_slab_bytes=slab, slab_pad_128=(-slab) % 128,
                 full_waves_per_slab=slab // 1024, tail_bytes=slab % 1024,
                 final_slab_bytes=stride % slab or slab,
                 all_slabs_full_aligned_waves=check['coalesced'] and slab % 1024 == 0 and stride % slab == 0,
                 tail_policy='predicate partial vectors; scalar remainder; never overread')
    return check


def proposal(k, f, hw, model):
    name = k['name']
    occ = solve_lds(k, hw)
    after = occ['after']
    plan = scenario(name, model)
    shape = plan['shape']
    isa = hw['isa_constants']
    params = dict(wgs=after['wgs_per_cu'], cus=isa['n_cu_per_gpu'], budget=isa['l2_bytes_per_gpu'])
    if 'K' in shape:
        tile = solve_l2(**shape, **params, waves_per_wg=after['waves_per_wg'], lds_bytes=after['lds_bytes'])
    else:
        tile = solve_stream(**shape, **params)
    wg = k['math_ir']['wg_scenario']
    spec = dict(threads_per_wg=wg['threads_per_wg'], vgpr=k['vgpr_count'], sgpr=k['sgpr_count'],
                lds_bytes=after['lds_bytes'], text_bytes=k['text_bytes'],
                vgpr_spill_count=k['vgpr_spill_count'], private_segment_fixed_size=k['scratch_bytes'])
    kernel = dict(name=name, category='memory', delta_ms=0, block_size=spec['threads_per_wg'],
                  spills=k['vgpr_spill_count'] + k['sgpr_spill_count'],
                  **{field: spec[field] for field in ('vgpr', 'sgpr', 'lds_bytes', 'text_bytes')})
    return dict(schema_version='1.0', id=f"{f['sha256'][:12]}:{name}:memory_tile",
                title=f"{name}: {tile['BM']}x{tile['BN']}x{tile['BK']} {tile['kind']} scenario",
                workload=k['reconfiguration_proposals'][0]['workload'], target_kernel=name,
                description='Static memory hypothesis only. Preserve ABI, dependencies and synchronization.',
                kernel_spec=spec, kernels=[kernel], expected_dispatch_delta=0, expected_step_ms_delta=0,
                code_constraints=dict(max_vgpr=spec['vgpr'], max_text_bytes=spec['text_bytes'], max_spills=0),
                abi={key: k[key] for key in ('kernarg_bytes', 'hidden_block_count_x_offset')},
                wg_source=wg['source'], lds=occ, scenario=plan, tile=tile,
                buffer_x4_count=k['opcode_histogram'].get('buffer_load_dwordx4', 0),
                global_payload=global_plan(shape, tile))


def optimize_all(hw_path=HW, model_path=MODEL, catalog_path=CATALOG):
    hw, h = load(hw_path, 'hw')
    model, m = load(model_path, 'model')
    catalog, c = load(catalog_path, 'catalog')
    if catalog['hw_sha256'] != h or catalog['arch'] != hw['arch']:
        raise ValueError('hardware/catalog mismatch')
    proposals = [proposal(k, f, hw, model) for f in catalog['files'] for k in f['kernels']]
    names = {p['target_kernel'] for p in proposals}
    reduced = {p['target_kernel'] for p in proposals if p['lds']['catalog_target_bytes'] is not None}
    if len(proposals) != len(names) or len(names) != catalog['kernel_count'] or reduced != set(TARGETS):
        raise ValueError('incomplete/duplicate catalog or missing reductions')
    return dict(schema_version='1.0', arch=hw['arch'], hw_id=hw['spec_id'], model_id=model['spec_id'],
                sha256=dict(hw=h, model=m, catalog=c), kernel_count=len(names),
                scope='One GPU. Static bounds, not measured hits, runtime mappings or speedups.',
                assumptions=['Balanced routing: ceil(expected unique experts), ceil(routes/experts) row envelope.',
                             'Contiguous resident WG window at common K; aligned array bases, compact rows; one slab live.',
                             'One packed A stage, register-streamed B, FP32 C; compact panel scales.',
                             'Read banks per 128 B phase; x4 checks assume aligned allocation plus payload pitch.',
                             'Reserve LDS explicitly where register-only ceiling exceeds 24 waves.'],
                proposals=proposals)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--hw', type=Path, default=HW)
    cli.add_argument('--model', type=Path, default=MODEL)
    cli.add_argument('--catalog', type=Path, default=CATALOG)
    cli.add_argument('--out', type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--optimize-all', action='store_true')
    mode.add_argument('--check-lds-banks', action='store_true')
    mode.add_argument('--check-alignment', action='store_true')
    cli.add_argument('--kernel', help='emit only this symbol as one iron-rule proposal')
    cli.add_argument('--access', choices=['row-major', 'transposed', 'xor-swizzled'], default='transposed')
    for key, default in [('rows', None), ('cols', None), ('elem-bytes', 4), ('shift', 0),
                         ('xor-unit', 1), ('base', 0), ('lane-stride', 16),
                         ('row-stride', 1024), ('wave-stride', 1024)]:
        cli.add_argument('--' + key, type=int, default=default)
    args = cli.parse_args()
    try:
        if args.optimize_all:
            result = optimize_all(args.hw, args.model, args.catalog)
            if args.kernel:
                result = next((p for p in result['proposals'] if p['target_kernel'] == args.kernel), None)
                if result is None:
                    raise ValueError('unknown kernel')
        else:
            load(args.hw, 'hw')
            if args.check_lds_banks:
                result = analyze_banks(args.rows, args.cols, args.elem_bytes, args.access, args.shift, args.xor_unit)
            else:
                result = check_alignment(args.base, args.lane_stride, args.row_stride, args.wave_stride)
        data = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
        if args.out:
            if args.out.resolve() in {p.resolve() for p in (args.hw, args.model, args.catalog)}:
                raise ValueError('refusing to overwrite an input')
            args.out.write_text(data, encoding='utf-8')
        else:
            print(data, end='')
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
        cli.error(str(error))


if __name__ == '__main__':
    main()
