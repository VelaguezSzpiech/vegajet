"""Deterministic closed-form CPU + DDR4 + PCIe + NVMe offload physics.

All byte counts are bytes; all times are milliseconds unless a name ends in
``_us``. Every hardware constant is read from the sealed gfx906 profile or the
sealed host_cpu_ram_pcie profile; no function accepts a bandwidth override.

Strategies
----------
cpu_moe      fraction f of routed-expert weights lives in host DDR4 RAM and is
             computed on the Threadripper 1920X (AVX2) from RAM.
pcie_stream  fraction f of routed-expert weights lives in host DDR4 RAM and is
             streamed H2D to the MI50s each step (double-buffered when overlap).
hybrid       fraction f is split 50/50 between CPU-RAM compute and PCIe stream.
layer_split  fraction f of complete transformer layers (all weights) is moved to
             host RAM and executed on the host CPU with activation handoff.
nvme_tier    fraction f of routed-expert weights lives on NVMe (io_uring
             O_DIRECT) and is fetched through a host staging buffer each step.
"""
import math

MODES = ('cpu_moe', 'pcie_stream', 'hybrid', 'layer_split', 'nvme_tier')
BOTTLENECK_TAGS = ('HBM2_BOUND', 'DDR4_BW_BOUND', 'CPU_AVX2_BOUND',
                   'PCIE_H2D_BOUND', 'NVME_IO_BOUND')

_GBS_TO_BYTES_PER_MS = 1e6  # 1 GB/s == 1e9 B/s == 1e6 B/ms


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name}: expected finite positive number')
    return float(value)


def _nonneg(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name}: expected finite nonnegative number')
    return float(value)


def _role_totals(model):
    totals = model['totals']
    by = totals.get('backbone_by_role') or totals['by_role']
    return {role: int(row['bytes']) for role, row in by.items()}


def _backbone_patterns(model):
    return [p for p in model['patterns']
            if not p.get('vision') and not p.get('drafter')]


def _params_per_byte(model, roles, byte_count):
    """Derive effective parameters per weight byte from sealed tensor patterns."""
    if byte_count <= 0:
        return 2.0
    params = sum(int(p['count']) * int(p['rows']) * int(p['cols'])
                 for p in _backbone_patterns(model) if p['role'] in roles)
    return params / byte_count if params > 0 else 2.0


def _active_anchors(model):
    table = model.get('active_bytes_per_step')
    if table:
        anchors = []
        for row in table.values():
            m = int(row['m_tokens'])
            anchors.append((m, {'routed_active_full_bytes': float(row['routed_active_full_bytes']),
                                'dense_per_gpu_bytes': float(row['dense_per_gpu_bytes']),
                                'expected_unique_experts_total_40l':
                                    float(row.get('expected_unique_experts_total_40l', 0.0))}))
        anchors.sort(key=lambda x: x[0])
        return anchors
    # Generic fallback for models without precomputed active-step anchors.
    by = _role_totals(model)
    routed = float(by.get('routed-expert', 0))
    dense = float(sum(by.get(k, 0) for k in ('dense', 'router', 'shared-expert', 'norm')))
    arch = model.get('architecture', {})
    prune = model.get('prune_summary', {})
    tp = int(model.get('serving_config', {}).get('tp', 3))
    n_used = float(arch.get('n_expert_used', 6))
    kept = float(prune.get('kept_mean_per_layer') or 0.0)
    frac = min(1.0, n_used / kept) if kept > 0 else min(1.0, n_used)
    row = {'routed_active_full_bytes': routed * frac,
           'dense_per_gpu_bytes': dense / max(1, tp),
           'expected_unique_experts_total_40l': max(1.0, n_used * 40.0)}
    return [(1, row)]


def _interp(anchors, m, key):
    if m <= anchors[0][0]:
        return anchors[0][1][key]
    for (m0, d0), (m1, d1) in zip(anchors, anchors[1:]):
        if m <= m1:
            t = (m - m0) / (m1 - m0)
            return d0[key] + (d1[key] - d0[key]) * t
    return anchors[-1][1][key]


def active_profile(model, batch):
    """Per-step active weight bytes and FLOPs for a batch of M tokens."""
    if type(batch) is not int or batch < 1:
        raise ValueError('batch must be a positive integer')
    anchors = _active_anchors(model)
    tp = int(model['serving_config']['tp'])
    by = _role_totals(model)
    routed_total = by['routed-expert']
    nonrouted_roles = ('dense', 'router', 'shared-expert', 'norm')
    nonrouted_total = sum(by.get(k, 0) for k in nonrouted_roles)
    routed_active = max(0.0, _interp(anchors, batch, 'routed_active_full_bytes'))
    dense_per_gpu = max(0.0, _interp(anchors, batch, 'dense_per_gpu_bytes'))
    dense_active_full = dense_per_gpu * tp
    unique = max(1.0, _interp(anchors, batch, 'expected_unique_experts_total_40l'))
    routed_ratio = _params_per_byte(model, {'routed-expert'}, routed_total)
    nonrouted_ratio = _params_per_byte(model, {'dense', 'router', 'shared-expert', 'norm'},
                                       nonrouted_total)
    # One-token path weight bytes (anchor m=1) define the per-token FLOP path;
    # compute scales linearly with token count, memory traffic uses unique experts.
    routed_m1 = max(0.0, _interp(anchors, 1, 'routed_active_full_bytes'))
    dense_m1_full = max(0.0, _interp(anchors, 1, 'dense_per_gpu_bytes')) * tp
    routed_flops_per_token = 2.0 * routed_m1 * routed_ratio
    dense_flops_per_token = 2.0 * dense_m1_full * nonrouted_ratio
    routed_flops = routed_flops_per_token * batch
    dense_flops = dense_flops_per_token * batch
    arch = model.get('architecture', {})
    n_layer = int(arch.get('n_layer') or model.get('prune_summary', {}).get('layers_present') or 40)
    d_model = int(arch.get('d_model') or 5120)
    return dict(batch=batch, tp=tp, routed_total=routed_total, nonrouted_total=nonrouted_total,
                backbone_bytes=int(model['totals']['backbone_bytes']),
                routed_active=routed_active, dense_active_full=dense_active_full,
                dense_per_gpu=dense_per_gpu, unique_experts=unique,
                routed_flops=routed_flops, dense_flops=dense_flops,
                n_layer=n_layer, d_model=d_model)


def pure_gpu_time_ms(hw, prof):
    """Roofline time (ms) for a fully HBM2-resident step (also the f=0 reference)."""
    return _gpu_work_ms(hw, prof['routed_active'] + prof['dense_active_full'],
                        prof['routed_flops'] + prof['dense_flops'], prof['tp'])['gpu_work_ms']


def _gpu_work_ms(hw, gpu_hbm_bytes, gpu_flops, tp):
    _nonneg(gpu_hbm_bytes, 'gpu_hbm_bytes')
    _nonneg(gpu_flops, 'gpu_flops')
    agg_bw = _positive(hw['aggregate_hbm_bw_gbs'], 'aggregate_hbm_bw_gbs')
    peak_tops = _positive(hw['compute_peaks_per_gpu']['dp4a_int8_tops'],
                          'dp4a_int8_tops')
    hbm_ms = gpu_hbm_bytes / (agg_bw * _GBS_TO_BYTES_PER_MS)
    compute_ms = gpu_flops / (peak_tops * 1e12 * tp) * 1000.0
    return dict(gpu_hbm_ms=hbm_ms, gpu_compute_ms=compute_ms,
                gpu_work_ms=max(hbm_ms, compute_ms))


def _base_vram(model):
    tp = int(model['serving_config']['tp'])
    plan = model['resident_ledger']
    if (plan['spec_id'] != model['spec_id'] or
            [r['rank'] for r in plan['ranks']] != list(range(tp))):
        raise ValueError('missing or inconsistent resident ranks')
    used = [int(r['used']) for r in sorted(plan['ranks'], key=lambda r: r['rank'])]
    shard = model['tp_sharding_summary']
    backbone_per_gpu = int(shard['backbone_per_gpu_bytes'])
    kv_scratch = max(0, max(used) - backbone_per_gpu)
    return dict(tp=tp, used_by_rank=used, backbone_per_gpu=backbone_per_gpu,
                kv_scratch=kv_scratch, used_max=max(used))


def _host_constants(host):
    cpu = host['host_cpu']
    ram = host['system_ram']
    pcie = host['pcie']
    nvme = host['nvme']
    return dict(
        ddr4_gbs=_positive(cpu['effective_ddr4_bw_gbs'], 'effective_ddr4_bw_gbs'),
        avx2_gops=_positive(cpu['effective_avx2_int8_gops'], 'effective_avx2_int8_gops'),
        avx2_fp32_gflops=_positive(cpu['effective_avx2_fp32_gflops'], 'effective_avx2_fp32_gflops'),
        ram_usable=_positive(ram['usable_offload_bytes'], 'usable_offload_bytes'),
        ram_total=_positive(ram['total_bytes'], 'total_bytes'),
        h2d_gbs=_positive(pcie['h2d_gbs_per_card'], 'h2d_gbs_per_card'),
        d2h_gbs=_positive(pcie['d2h_gbs_per_card'], 'd2h_gbs_per_card'),
        h2d_lat_us=_nonneg(pcie['h2d_latency_us'], 'h2d_latency_us'),
        d2h_lat_us=_nonneg(pcie['d2h_latency_us'], 'd2h_latency_us'),
        sync_us=_nonneg(pcie['sync_us_per_transfer'], 'sync_us_per_transfer'),
        nvme_bw_gbs=_positive(nvme['effective_bw_gbs'], 'effective_bw_gbs'),
        nvme_iops=_positive(nvme['effective_iops'], 'effective_iops'),
        nvme_block=int(nvme['io_block_bytes']),
        nvme_lat_us=_nonneg(nvme['sync_4k_latency_us'], 'sync_4k_latency_us'),
    )


def simulate_offload(hw, host, model, mode, offload_frac, batch=1, overlap=False):
    """Return the deterministic placement, timing, tok/s and bottleneck report."""
    if mode not in MODES:
        raise ValueError(f'unknown offload mode: {mode}')
    if type(offload_frac) not in (int, float) or not math.isfinite(offload_frac) \
            or not 0.0 <= offload_frac <= 1.0:
        raise ValueError('offload_frac must be finite in [0, 1]')
    if type(batch) is not int or batch < 1:
        raise ValueError('batch must be a positive integer')
    if type(overlap) is not bool:
        raise ValueError('overlap must be a boolean')
    f = float(offload_frac)
    prof = active_profile(model, batch)
    tp = prof['tp']
    c = _host_constants(host)
    base = _base_vram(model)
    gpus = sorted(hw['gpus'], key=lambda g: g['rank'])
    ceil_per_gpu = min(int(hw['isa_constants']['vram_ceiling_bytes_per_gpu']),
                       min(int(g['vram_ceiling_bytes']) for g in gpus))

    R_total = prof['routed_total']
    D_total = prof['nonrouted_total']
    B_total = prof['backbone_bytes']
    R_active = prof['routed_active']
    D_active = prof['dense_active_full']
    R_flops = prof['routed_flops']
    D_flops = prof['dense_flops']

    # Per-mode placement and resource split.
    offloaded_weights = 0.0
    ram_used = 0.0
    nvme_used = 0.0
    stream_bytes = 0.0       # PCIe H2D weight bytes per step
    nvme_bytes = 0.0         # NVMe fetched weight bytes per step
    cpu_bytes = 0.0          # CPU DDR4 weight bytes read per step
    cpu_flops = 0.0
    gpu_hbm_bytes = D_active
    gpu_flops = D_flops
    act_layers_frac = 0.0
    n_chunks = 1

    if mode == 'cpu_moe':
        offloaded_weights = f * R_total
        ram_used = offloaded_weights
        gpu_hbm_bytes = (1.0 - f) * R_active + D_active
        gpu_flops = (1.0 - f) * R_flops + D_flops
        cpu_bytes = f * R_active
        cpu_flops = f * R_flops
        act_layers_frac = f
    elif mode == 'pcie_stream':
        offloaded_weights = f * R_total
        ram_used = offloaded_weights
        stream_bytes = f * R_active
        gpu_hbm_bytes = (1.0 - f) * R_active + D_active
        gpu_flops = R_flops + D_flops  # streamed experts still execute on GPU
        if stream_bytes > 0:
            n_chunks = max(1, int(math.ceil(prof['unique_experts'] * f)))
    elif mode == 'hybrid':
        f_cpu, f_stream = f / 2.0, f / 2.0
        offloaded_weights = f * R_total
        stream_bytes = f_stream * R_active
        cpu_bytes = f_cpu * R_active
        cpu_flops = f_cpu * R_flops
        gpu_hbm_bytes = (1.0 - f) * R_active + D_active
        gpu_flops = (1.0 - f_cpu) * R_flops + D_flops
        act_layers_frac = f_cpu
        if stream_bytes > 0:
            n_chunks = max(1, int(math.ceil(prof['unique_experts'] * f_stream)))
        ram_used = offloaded_weights
    elif mode == 'layer_split':
        offloaded_weights = f * B_total
        ram_used = offloaded_weights
        cpu_bytes = f * (R_active + D_total)
        gpu_hbm_bytes = (1.0 - f) * (R_active + D_active)
        cpu_flops = f * (R_flops + D_flops)
        gpu_flops = (1.0 - f) * (R_flops + D_flops)
        act_layers_frac = f
    elif mode == 'nvme_tier':
        offloaded_weights = f * R_total
        nvme_used = offloaded_weights
        nvme_bytes = f * R_active
        gpu_hbm_bytes = (1.0 - f) * R_active + D_active
        gpu_flops = R_flops + D_flops
        if nvme_bytes > 0:
            n_chunks = max(1, int(math.ceil(prof['unique_experts'] * f)))

    # Host staging / GPU double buffers for streamed tiers.
    chunk_bytes_total = (stream_bytes / n_chunks) if stream_bytes > 0 else 0.0
    host_staging_bytes = 2.0 * ((stream_bytes / n_chunks) if stream_bytes > 0 else 0.0)
    host_staging_bytes += 2.0 * ((nvme_bytes / n_chunks) if nvme_bytes > 0 else 0.0)
    gpu_buffer_per_rank = 2.0 * chunk_bytes_total / tp if stream_bytes > 0 else 0.0
    if nvme_bytes > 0:
        gpu_buffer_per_rank += 2.0 * (nvme_bytes / n_chunks) / tp
    ram_used += host_staging_bytes

    # VRAM ledger: base measured high-water minus freed resident weights + buffers.
    freed_per_rank = offloaded_weights / tp
    vram_used_per_rank = [int(round(used - freed_per_rank + gpu_buffer_per_rank))
                          for used in base['used_by_rank']]
    vram_used_total = sum(vram_used_per_rank)
    vram_ok = all(used <= ceil_per_gpu for used in vram_used_per_rank)
    ram_ok = ram_used <= c['ram_usable'] and ram_used <= c['ram_total']

    # GPU work.
    gpu = _gpu_work_ms(hw, gpu_hbm_bytes, gpu_flops, tp)
    gpu_work_ms = gpu['gpu_work_ms']

    # CPU path (Threadripper 1920X in DDR4 RAM).
    cpu_ddr4_ms = cpu_bytes / (c['ddr4_gbs'] * _GBS_TO_BYTES_PER_MS)
    cpu_avx2_ms = cpu_flops / (c['avx2_gops'] * _GBS_TO_BYTES_PER_MS)
    act_bytes = act_layers_frac * prof['n_layer'] * batch * prof['d_model'] * 2.0
    d2h_act_us = (c['d2h_lat_us'] + act_bytes / (c['d2h_gbs'] * 1000.0)) if act_bytes > 0 else 0.0
    h2d_out_us = (c['h2d_lat_us'] + act_bytes / (c['h2d_gbs'] * 1000.0)) if act_bytes > 0 else 0.0
    sync_ms = (c['sync_us'] / 1000.0) if (cpu_bytes > 0 or cpu_flops > 0 or
                                          stream_bytes > 0 or nvme_bytes > 0) else 0.0
    transfer_ms = (d2h_act_us + h2d_out_us) / 1000.0
    cpu_offload_ms = (max(cpu_ddr4_ms, cpu_avx2_ms) + transfer_ms) if (cpu_bytes > 0 or cpu_flops > 0) else 0.0

    # PCIe stream path.
    h2d_stream_ms = stream_bytes / (c['h2d_gbs'] * _GBS_TO_BYTES_PER_MS)

    # NVMe path.
    if nvme_bytes > 0:
        nvme_bw_ms = nvme_bytes / (c['nvme_bw_gbs'] * _GBS_TO_BYTES_PER_MS)
        n_io = int(math.ceil(nvme_bytes / c['nvme_block']))
        nvme_iops_ms = (n_io / c['nvme_iops']) * 1000.0
        nvme_io_ms = max(nvme_bw_ms, nvme_iops_ms) + c['nvme_lat_us'] / 1000.0
        nvme_h2d_ms = nvme_bytes / (c['h2d_gbs'] * _GBS_TO_BYTES_PER_MS)
    else:
        nvme_bw_ms = nvme_iops_ms = nvme_io_ms = nvme_h2d_ms = 0.0
    nvme_offload_ms = nvme_io_ms + nvme_h2d_ms

    # Combine stages.
    pipeline_fill_ms = 0.0
    if mode in ('cpu_moe', 'layer_split'):
        if f == 0.0:
            total_ms = gpu_work_ms
        elif overlap:
            total_ms = max(gpu_work_ms, cpu_offload_ms) + sync_ms
        else:
            total_ms = gpu_work_ms + cpu_offload_ms + sync_ms
    elif mode == 'pcie_stream':
        if stream_bytes == 0.0:
            total_ms = gpu_work_ms
        elif overlap:
            pipeline_fill_ms = min(h2d_stream_ms, gpu_work_ms) / n_chunks
            total_ms = max(gpu_work_ms, h2d_stream_ms) + pipeline_fill_ms + sync_ms
        else:
            total_ms = gpu_work_ms + h2d_stream_ms + sync_ms
    elif mode == 'hybrid':
        if f == 0.0:
            total_ms = gpu_work_ms
        elif overlap:
            if stream_bytes > 0:
                pipeline_fill_ms = min(h2d_stream_ms, gpu_work_ms) / n_chunks
            total_ms = max(gpu_work_ms, h2d_stream_ms, cpu_offload_ms) + pipeline_fill_ms + sync_ms
        else:
            total_ms = gpu_work_ms + h2d_stream_ms + cpu_offload_ms + sync_ms
    else:  # nvme_tier
        if nvme_bytes == 0.0:
            total_ms = gpu_work_ms
        elif overlap:
            pipeline_fill_ms = (nvme_io_ms + nvme_h2d_ms) / n_chunks
            total_ms = max(gpu_work_ms, nvme_io_ms, nvme_h2d_ms) + pipeline_fill_ms + sync_ms
        else:
            total_ms = gpu_work_ms + nvme_offload_ms + sync_ms

    serial_sum_ms = gpu_work_ms + cpu_offload_ms + h2d_stream_ms + nvme_offload_ms + sync_ms
    pure_ms = pure_gpu_time_ms(hw, prof)

    # Effective bottleneck resource table (times are wall-clock contributions).
    pcie_resource_ms = h2d_stream_ms + nvme_h2d_ms + transfer_ms
    resources = {
        'HBM2_BOUND': gpu_work_ms,
        'DDR4_BW_BOUND': cpu_ddr4_ms,
        'CPU_AVX2_BOUND': cpu_avx2_ms,
        'PCIE_H2D_BOUND': pcie_resource_ms,
        'NVME_IO_BOUND': nvme_io_ms,
    }
    bottleneck = max(BOTTLENECK_TAGS, key=lambda tag: (resources[tag],
                                                      -BOTTLENECK_TAGS.index(tag)))
    rejected = None
    if not ram_ok:
        rejected = ('RAM_OOM',
                    f'RAM used {int(ram_used)} B exceeds usable offload budget '
                    f'{int(c["ram_usable"])} B (total {int(c["ram_total"])} B)')
    elif not vram_ok:
        rejected = ('VRAM_OOM',
                    f'VRAM per rank {[int(v) for v in vram_used_per_rank]} B exceeds ceiling '
                    f'{ceil_per_gpu} B')
    if rejected is not None:
        bottleneck_override = rejected[0]
    else:
        bottleneck_override = None

    total_ok = total_ms > 0 and all(math.isfinite(x) for x in
                                    (total_ms, pure_ms, gpu_work_ms, cpu_offload_ms))
    if not total_ok:
        raise ValueError('nonfinite offload timing')
    tok_s = (batch * 1000.0 / total_ms) if rejected is None else None
    status = 'REJECTED' if rejected else 'OK'
    weights_placement = {
        'hbm2_bytes': int(B_total - offloaded_weights),
        'ddr4_ram_bytes': int(offloaded_weights if mode != 'nvme_tier' else 0.0),
        'nvme_bytes': int(nvme_used),
    }
    return dict(
        ok=rejected is None,
        status=status,
        reject_reason=None if rejected is None else rejected[1],
        bottleneck=bottleneck_override if rejected else bottleneck,
        bottleneck_resources_ms={k: resources[k] for k in BOTTLENECK_TAGS},
        mode=mode,
        offload_frac=f,
        batch=batch,
        overlap=overlap,
        tokens_per_step=batch,
        step_ms=total_ms,
        tok_s=tok_s,
        pure_gpu_ms=pure_ms,
        speedup_vs_pure_gpu=(pure_ms / total_ms) if total_ms > 0 else None,
        memory=dict(
            tier_weights_placement_bytes=weights_placement,
            vram_ceiling_bytes_per_gpu=ceil_per_gpu,
            vram_used_bytes_per_rank=[int(v) for v in vram_used_per_rank],
            vram_used_bytes_total=int(vram_used_total),
            vram_used_gib_per_gpu=[round(v / (1024.0 ** 3), 3)
                                   for v in vram_used_per_rank],
            ram_used_bytes=int(ram_used),
            ram_usable_bytes=int(c['ram_usable']),
            ram_total_bytes=int(c['ram_total']),
            ram_used_gib=round(ram_used / (1024.0 ** 3), 3),
            nvme_used_bytes=int(nvme_used),
            nvme_used_gib=round(nvme_used / (1024.0 ** 3), 3),
            gpu_buffer_bytes_per_rank=round(gpu_buffer_per_rank, 3),
            host_staging_bytes=int(host_staging_bytes),
            kv_scratch_bytes_per_rank=base['kv_scratch'],
        ),
        times_ms=dict(
            gpu_work_ms=gpu_work_ms,
            gpu_hbm_ms=gpu['gpu_hbm_ms'],
            gpu_compute_ms=gpu['gpu_compute_ms'],
            cpu_offload_ms=cpu_offload_ms,
            cpu_ddr4_bw_ms=cpu_ddr4_ms,
            cpu_avx2_ms=cpu_avx2_ms,
            pcie_d2h_act_us=d2h_act_us,
            pcie_h2d_out_us=h2d_out_us,
            pcie_stream_ms=h2d_stream_ms,
            pcie_nvme_h2d_ms=nvme_h2d_ms,
            nvme_ms=nvme_offload_ms,
            nvme_bw_ms=nvme_bw_ms,
            nvme_iops_ms=nvme_iops_ms,
            sync_ms=sync_ms,
            pipeline_fill_ms=pipeline_fill_ms,
            serial_sum_ms=serial_sum_ms,
            overlap_adjusted_total_ms=total_ms,
        ),
        physics=dict(
            active_routed_bytes=prof['routed_active'],
            active_dense_bytes=prof['dense_active_full'],
            active_unique_experts=prof['unique_experts'],
            routed_flops=prof['routed_flops'],
            dense_flops=prof['dense_flops'],
            gpu_resident_hbm_bytes=gpu_hbm_bytes,
            gpu_flops=gpu_flops,
            cpu_ddr4_bytes=cpu_bytes,
            cpu_flops=cpu_flops,
            streamed_bytes_per_step=stream_bytes,
            nvme_bytes_per_step=nvme_bytes,
            activation_bytes_per_step=act_bytes,
            n_chunks=n_chunks,
        ),
    )
