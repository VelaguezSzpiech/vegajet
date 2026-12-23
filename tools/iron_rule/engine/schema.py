"""The published proposal grammar is also the runtime validator (stdlib only)."""
import json
import re
from math import fsum, isclose, isfinite

PROPOSAL_WORKLOADS = ('repeat128', 'prose64', 'code64', 'raw_m1', 'prefill256',
                      'prefill1200', 'prefill3200', 'tag_h128_w38', 'legacy_indexed_token')


def strict_loads(raw):
    def pairs(items):
        obj = {}
        for k, v in items:
            if k in obj:
                raise ValueError(f'duplicate JSON key: {k}')
            obj[k] = v
        return obj

    def number(token):
        value = float(token)
        if not isfinite(value):
            raise ValueError('nonfinite JSON number')
        return value

    return json.loads(raw, object_pairs_hook=pairs, parse_float=number, parse_constant=number)


def _object(required, **optional):
    return {'type': 'object', 'additionalProperties': False, 'required': list(required),
            'properties': {**required, **optional}}


COUNT = {'type': 'integer', 'minimum': 0, 'maximum': 2**63-1}
POSITIVE = dict(COUNT, minimum=1)
DELTA = {'type': 'integer', 'minimum': -2047, 'maximum': 2047}
STR = {'type': 'string', 'minLength': 1}
NUMBER = {'type': 'number'}
SHA256 = {'type': 'string', 'minLength': 64, 'maxLength': 64, 'pattern': '^[0-9a-f]{64}$'}
ABI = _object({'kernarg_bytes': POSITIVE, 'hidden_block_count_x_offset': dict(COUNT, type=['integer', 'null'])})
KERNEL = _object({
    'name': STR, 'abi': ABI, 'vgpr': POSITIVE, 'sgpr': POSITIVE,
    'lds_bytes': COUNT, 'dynamic_lds_bytes': COUNT, 'text_bytes': POSITIVE,
    'vgpr_spill_count': COUNT, 'sgpr_spill_count': COUNT, 'private_segment_fixed_size': COUNT,
    'uses_dynamic_stack': {'type': 'boolean'}, 'dispatches': POSITIVE,
    'block_size': POSITIVE, 'grid': POSITIVE, 'active_wgs': POSITIVE,
    'hbm_bytes': COUNT, 'ops_dp4a': COUNT, 'flops_fp16': COUNT, 'flops_fp32': COUNT,
    'bar0_bytes': COUNT, 'bar0_syncs': COUNT, 'delta_ms': NUMBER,
}, notes=STR, hw_sha256=SHA256, hsaco_sha256=SHA256, baseline_sha256=SHA256,
   k_eff={'type': 'number', 'exclusiveMinimum': 0, 'maximum': 6})
KERNEL['description'] = ('grid and active_wgs are workgroups per launch. Traffic, ops, syncs and '
                         'delta_ms are totals per critical rank per step. text_bytes is the section size.')

# --- Radical Iron Rule extensions -------------------------------------------------------------
# All blocks are optional and only valid for their matching proposal `kind`, so every legacy
# v2 kernel-delta proposal validates byte-for-byte identically.
PROPOSAL_KINDS = ('kernel_delta', 'fusion_chain', 'async_bar0_overlap', 'phrase_mtp')

INTERMEDIATE = _object({
    'name': STR,
    'shape': {'type': 'array', 'minItems': 1, 'maxItems': 8, 'items': POSITIVE},
    'dtype_bytes': POSITIVE,
}, copies=POSITIVE, calls_per_step=POSITIVE, notes=STR)

MEMBER_RESOURCES = _object({
    'name': STR, 'vgpr': POSITIVE, 'sgpr': POSITIVE,
    'lds_bytes': COUNT, 'dynamic_lds_bytes': COUNT, 'text_bytes': POSITIVE,
    'calls_per_step': POSITIVE,
}, notes=STR)

FUSION_CHAIN = _object({
    'member_resources': {'type': 'array', 'minItems': 2, 'maxItems': 8, 'items': MEMBER_RESOURCES},
    'intermediates': {'type': 'array', 'minItems': 1, 'maxItems': 32, 'items': INTERMEDIATE},
    'eliminated_launches': POSITIVE,
    'eliminated_barriers': COUNT,
    'eliminated_hbm_bytes': COUNT,
    'roundtrip_us': NUMBER,
    'eliminated_aql_us': NUMBER,
    'source_buckets': {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': STR},
}, notes=STR)

EPOCH_ORDERING = _object({
    'base_epoch': COUNT, 'in_flight_epochs': POSITIVE, 'epoch_stride': POSITIVE,
    'monotonic_epochs': {'type': 'boolean'},
    'poll_ge_not_eq': {'type': 'boolean'},
    'sticky_abort': {'type': 'boolean'},
    'threadfence_system_before_flag': {'type': 'boolean'},
    'drain_stores_before_flag': {'type': 'boolean'},
    'vmcnt0_before_flag': {'type': 'boolean'},
    'acquire_wbinvl1_vol': {'type': 'boolean'},
    'lockstep_submission': {'type': 'boolean'},
    'ring_tiles': POSITIVE,
    'host_timeout_ms': {'type': 'number', 'minimum': 1},
}, notes=STR)

ASYNC_BAR0_OVERLAP = _object({
    'local_compute_us': {'type': 'number', 'exclusiveMinimum': 0},
    'bar0_payload_bytes': POSITIVE, 'bar0_syncs': COUNT,
    'bar0_us': NUMBER, 'serial_us': NUMBER, 'overlapped_us': NUMBER, 'overlap_savings_us': NUMBER,
    'target_buckets': {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': STR},
    'epoch_ordering': EPOCH_ORDERING,
    'added_packets': COUNT,
}, notes=STR)

PHRASE_ROW = _object({'phrase_len': POSITIVE, 'steps': POSITIVE})

PHRASE_MTP = _object({
    'phrase_histogram': {'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': PHRASE_ROW},
    'verify_budget_M': POSITIVE, 'baseline_M': POSITIVE,
    'verify_cost_delta_ms': NUMBER, 'draft_ms_delta': NUMBER,
    'aql_packets_delta': DELTA,
    'target_buckets': {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': STR},
}, notes=STR)

FLAG_ROW = _object({'name': STR, 'value': STR})

# --- Rung 1/2 bounded-quality channel (opus_rung12) --------------------------------------------
# A separate scoreboard: `quality_tier` other than 'lossless' requires exactly one
# `bounded_quality` block and is only valid for the default kernel_delta kind. Lossless proposals
# never carry either field, so every legacy proposal and proof is byte-for-byte unchanged.
QUALITY_TIER_NAMES = ('lossless', 'q1_kl_001', 'q2_kl_002', 'q4_kl_0035')
FRACTION = {'type': 'number', 'minimum': 0, 'maximum': 1}

QUALITY_EVIDENCE = _object({
    'kl_nats': {'type': 'number', 'minimum': 0}, 'top1_agreement': FRACTION,
    'eval_tokens': POSITIVE,
    'source': dict(STR, enum=['live_teacher_forced', 'offline_teacher_forced', 'proxy', 'modeled']),
    'reference_arm': STR, 'artifact_sha256': SHA256,
}, notes=STR)

DYNAMIC_K = _object({
    'k_min': {'type': 'integer', 'minimum': 1, 'maximum': 6},
    'threshold': FRACTION,
    'k_eff_mean': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 6},
    'source': dict(STR, enum=['live_counter', 'router_trace', 'synthetic']),
    'tokens': POSITIVE,
}, renorm={'type': 'boolean'}, notes=STR)

FORMAT_REQUANT = _object({
    'from_format': dict(STR, enum=['t3']), 'to_format': dict(STR, enum=['q2']),
    'to_eta': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1},
    'eta_source': dict(STR, enum=['silicon_bench', 'modeled']),
    'artifact_sha256': SHA256,
}, notes=STR)

BOUNDED_QUALITY = _object({
    'evidence': QUALITY_EVIDENCE,
    'routed_buckets': {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': STR},
    'derived_delta_ms': NUMBER,
}, dynamic_k=DYNAMIC_K, format_requant=FORMAT_REQUANT, notes=STR)

PROPOSAL_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    '$id': 'https://vegajet.local/schemas/proposal.v2.json',
    'title': 'VegaJet Optimization Proposal',
    **_object({
        'schema_version': {'type': 'string', 'const': '2.0'}, 'id': STR, 'title': STR,
        'workload': dict(STR, enum=list(PROPOSAL_WORKLOADS)),
        'scope': dict(STR, enum=['step', 'token']),
        'expected_step_ms_delta': NUMBER, 'expected_accepted': dict(NUMBER, minimum=1),
        'expected_dispatch_delta': DELTA,
        'claims': _object({'min_speedup': dict(NUMBER, minimum=1), 'max_dispatch_delta': DELTA}),
        'kernels': {'type': 'array', 'minItems': 1, 'maxItems': 128, 'items': KERNEL},
    }, description=STR, target_tok_s=dict(NUMBER, exclusiveMinimum=0),
       M=POSITIVE, row_bytes=POSITIVE, extra_vram_bytes=COUNT,
       hw_sha256=SHA256, hsaco_sha256=SHA256, baseline_sha256=SHA256,
       kind=dict(STR, enum=list(PROPOSAL_KINDS)),
       fusion_chain=FUSION_CHAIN,
       async_bar0_overlap=ASYNC_BAR0_OVERLAP,
       phrase_mtp=PHRASE_MTP,
       quality_tier=dict(STR, enum=list(QUALITY_TIER_NAMES)),
       bounded_quality=BOUNDED_QUALITY,
       flags={'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': FLAG_ROW},
       conflicts_with={'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': STR}),
}


def _validate(value, rule, path):
    kind = rule['type']
    if kind == ['integer', 'null']:
        if value is None:
            return
        kind = 'integer'
    valid = {'integer': (int,), 'number': (int, float), 'object': (dict,),
             'array': (list,), 'string': (str,), 'boolean': (bool,)}
    if type(value) not in valid[kind]:
        raise ValueError(f'{path}: expected {kind}')
    if kind == 'object':
        unknown = value.keys() - rule['properties'].keys()
        missing = set(rule['required']) - value.keys()
        if unknown or missing:
            raise ValueError(f'{path}: unknown {sorted(unknown)}, missing {sorted(missing)}')
        for key, child in value.items():
            _validate(child, rule['properties'][key], f'{path}.{key}')
    elif kind == 'array':
        if not rule['minItems'] <= len(value) <= rule['maxItems']:
            raise ValueError(f'{path}: invalid array size')
        for i, child in enumerate(value):
            _validate(child, rule['items'], f'{path}[{i}]')
    elif kind == 'string':
        if (len(value) < rule.get('minLength', 0) or
                ('maxLength' in rule and len(value) > rule['maxLength']) or
                value != rule.get('const', value) or
                ('enum' in rule and value not in rule['enum']) or
                ('pattern' in rule and not re.fullmatch(rule['pattern'], value))):
            raise ValueError(f'{path}: invalid or unsupported string')
    elif kind in ('integer', 'number'):
        if (not isfinite(value) or value < rule.get('minimum', value)
                or value > rule.get('maximum', value)
                or ('exclusiveMinimum' in rule and value <= rule['exclusiveMinimum'])):
            raise ValueError(f'{path}: invalid or out of range')


def proposal_schema(workloads=None):
    """The published grammar; the workload names are those of the model's own baseline when it is given."""
    if workloads is None:
        return PROPOSAL_SCHEMA
    props = dict(PROPOSAL_SCHEMA['properties'], workload=dict(STR, enum=list(workloads)))
    return dict(PROPOSAL_SCHEMA, properties=props)


def normalize_proposal(proposal, workloads=None):
    """No legacy aliases or precedence rules: only one representation is valid."""
    _validate(proposal, proposal_schema(workloads), '$')
    names = [row['name'] for row in proposal['kernels']]
    if len(set(names)) != len(names):
        raise ValueError('duplicate kernel')
    kind = proposal.get('kind', 'kernel_delta')
    radical_blocks = ('fusion_chain', 'async_bar0_overlap', 'phrase_mtp')
    present = [block for block in radical_blocks if block in proposal]
    if kind == 'kernel_delta':
        if present:
            raise ValueError(f'radical block(s) {present} require an explicit matching kind')
    else:
        if present != [kind]:
            raise ValueError(f'kind={kind!r} requires exactly block {kind!r}; found {present}')
        if 'expected_accepted' not in proposal:
            raise ValueError(f'kind={kind!r} requires expected_accepted')
        if kind in ('fusion_chain', 'async_bar0_overlap') and len(proposal['kernels']) != 1:
            raise ValueError(f'kind={kind!r} requires exactly one fused/target kernel row')
    tier = proposal.get('quality_tier', 'lossless')
    if tier == 'lossless':
        if 'bounded_quality' in proposal:
            raise ValueError('bounded_quality requires a non-lossless quality_tier')
    else:
        if 'bounded_quality' not in proposal or kind != 'kernel_delta':
            raise ValueError(f'quality_tier={tier!r} requires a bounded_quality block on a kernel_delta proposal')
        bq = proposal['bounded_quality']
        if not ('dynamic_k' in bq or 'format_requant' in bq):
            raise ValueError('bounded_quality needs dynamic_k and/or format_requant')
        if 'expected_accepted' not in proposal:
            raise ValueError('bounded proposals require expected_accepted')
    if tier == 'lossless' and any('k_eff' in row for row in proposal['kernels']):
        raise ValueError('k_eff kernel rows are dynamic-k (lossy) and need a bounded quality_tier')
    return proposal


def validate_hardware(hw):
    isa, topo = hw['isa_constants'], hw['topology']
    tp = topo['tp']
    if (hw['arch'] != 'gfx906' or tp != topo['gpu_count'] or tp != 3 or
            [g['rank'] for g in hw['gpus']] != list(range(tp)) or
            any(g['vram_ceiling_bytes'] != isa['vram_ceiling_bytes_per_gpu'] or
                g['n_cu'] != isa['n_cu_per_gpu'] for g in hw['gpus']) or
            hw['min_gpu_hbm_bw_gbs'] != min(g['bw_hbm_gbs'] for g in hw['gpus']) or
            isa['l1i_bytes_per_cu'] != 16384):
        raise ValueError('inconsistent gfx906 profile')
    values = [hw['min_gpu_hbm_bw_gbs'], hw['launch_overhead']['aql_launch_us'],
              hw['launch_overhead']['empty_wg_launch_ns'], hw['pcie_bar0']['unidirectional_gbs'],
              hw['pcie_bar0']['sync_overhead_us_per_allreduce'],
              *(hw['compute_peaks_per_gpu'][k] for k in ('dp4a_int8_tops', 'fp16_tflops', 'fp32_tflops')),
              *(isa[k] for k in ('simd_per_cu', 'wavefront_size', 'vgpr_per_simd', 'sgpr_per_simd',
                                  'lds_bytes_per_cu', 'l2_bytes_per_gpu', 'vram_ceiling_bytes_per_gpu'))]
    if not all(type(v) in (float, int) and isfinite(v) and v > 0 for v in values):
        raise ValueError('invalid hardware constants')
    start = 0
    for row in hw['vgpr_occupancy_table']:
        if (row['vgpr_min'] != start or row['vgpr_max'] < start or
                row['waves_per_cu'] != row['waves_per_simd'] * isa['simd_per_cu']):
            raise ValueError('inconsistent VGPR bin')
        start = row['vgpr_max'] + 1
    points = hw['hbm_efficiency_vs_waves_per_simd']['points']
    if (start != isa['vgpr_per_simd']+1 or len(points) != hw['vgpr_occupancy_table'][0]['waves_per_simd']
            or any(pt['waves_per_simd'] != i or not 0 < pt['efficiency'] <= 1
                   for i, pt in enumerate(points, 1))):
        raise ValueError('incomplete VGPR or HBM table')


def validate_host_profile(host):
    """Validate the sealed host CPU + DDR4 + PCIe + NVMe offload profile."""
    if (type(host.get('schema_version')) is not int or host['schema_version'] != 1 or
            host.get('spec_type') != 'host' or host.get('spec_id') != 'host_cpu_ram_pcie'):
        raise ValueError('invalid host profile identity')
    cpu, ram, pcie, nvme = (host[k] for k in ('host_cpu', 'system_ram', 'pcie', 'nvme'))
    required_isa = {'avx2', 'fma', 'f16c', 'bmi2'}
    if not required_isa <= set(cpu['isa_flags']):
        raise ValueError('host CPU missing required AVX2/FMA/F16C/BMI2 flags')
    cache = cpu['cache']
    scalars = [cpu['cores'], cpu['threads'], cpu['numa_nodes'], cpu['base_mhz'], cpu['max_mhz'],
               cpu['effective_ddr4_bw_gbs'], cpu['effective_avx2_fp32_gflops'],
               cpu['effective_avx2_int8_gops'],
               *(cache[k] for k in ('line_bytes', 'l1d_bytes_per_core', 'l1i_bytes_per_core',
                                    'l2_bytes_per_core', 'l3_total_bytes')),
               *(cpu['measured'][k] for k in ('stream_triad_1t_gbs', 'stream_triad_12t_gbs',
                                              'stream_triad_24t_gbs', 'avx2_fp32_fma_1t_gflops',
                                              'avx2_fp32_fma_24t_gflops', 'avx2_int8_dot_1t_gops',
                                              'avx2_int8_dot_24t_gops')),
               ram['total_bytes'], ram['reserved_os_bytes'], ram['usable_offload_bytes'],
               ram['measured_bw_gbs'], ram['channels'],
               pcie['link_width'], pcie['link_speed_gts'], pcie['h2d_gbs_per_card'],
               pcie['d2h_gbs_per_card'], pcie['h2d_latency_us'], pcie['d2h_latency_us'],
               pcie['sync_us_per_transfer'],
               nvme['io_block_bytes'], nvme['seq_128k_qd32_gbs'], nvme['rand_4k_qd64_iops'],
               nvme['rand_4k_qd64_gbs'], nvme['sync_4k_latency_us'], nvme['effective_bw_gbs'],
               nvme['effective_iops']]
    if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in scalars):
        raise ValueError('invalid or nonpositive host hardware constants')
    if type(cpu['cores']) is not int or type(cpu['threads']) is not int or cpu['threads'] < cpu['cores']:
        raise ValueError('invalid host core/thread counts')
    if ram['usable_offload_bytes'] >= ram['total_bytes']:
        raise ValueError('usable offload RAM must be below total RAM')
    if ram['total_bytes'] != ram['memtotal_kb'] * 1024:
        raise ValueError('RAM total_bytes does not match memtotal_kb')
    cards = pcie['cards']
    if (not isinstance(cards, list) or len(cards) != 3 or
            [c['rank'] for c in cards] != [0, 1, 2] or
            any(c['current_link_width'] <= 0 or not c['bdf'] or not c['current_link_speed']
                for c in cards)):
        raise ValueError('invalid PCIe card link inventory')


# Baseline of a model other than DS41: plain engine timings, no DS41 kernel or phase rows.
MEASURED_FORMAT = 'measured_v1'
MEASURED_BASELINE_TEMPLATE = {
    'schema_version': 1, 'spec_type': 'baselines', 'format': MEASURED_FORMAT,
    'spec_id': '<file name without .json>', 'hw_id': '3x_mi50_gfx906', 'model_id': '<sealed model spec id>', 'tp': 3,
    'evidence': {
        'command': '<exact command line of the run>',
        'log': '<absolute path of the engine log>', 'log_sha256': '<64 hex>', 'engine_sha256': '<64 hex>',
        'kernels_sha256': {'<name>.hsaco': '<64 hex>'}, 'weights_sha256': {'<name>.g' 'guf': '<64 hex>'}},
    'workloads': {
        '<decode workload>': {
            'kind': 'decode', 'scope': 'step', 'chats': 8, 'mtp': 0, 'copies': 1, 'n': 64, 'prompt_tokens': 1024,
            'decoded': 504, 'steps': 63, 'wall_ms': 1260.0, 'drafted': 0, 'accepted': 0,
            'step_ms': 'wall_ms * copies / steps', 'accepted_tokens': 'decoded / steps',
            'tok_s': 'decoded * 1000 / wall_ms, all copies together',
            'repeats': 3, 'step_ms_min': 19.9, 'step_ms_max': 20.2,
            'launches': 578, 'fences': 1, 'launches_source': '<where the packet count comes from>',
            'kernel_profile': {'n': 32, 'steps': 31, 'step_ms': 20.4, 'note': '<how decode was told from prefill>'},
            'kernels': {'<profile stage>': {'calls': 40, 'stages': 40, 'total_ms': 1.5, 'mri_stamped': True}},
            'merged': {'<fused kernel>': {
                'source_calls': {'<profile stage>': 40}, 'note': '<state of the design>',
                'plan': {'dispatches': 40, 'grid': 60, 'active_wgs': 60, 'block_size': 256,
                         'abi': {'kernarg_bytes': 296, 'hidden_block_count_x_offset': None},
                         'min_hbm_bytes': 1, 'min_ops_dp4a': 0}}}},
        '<prefill workload>': {
            'kind': 'prefill', 'scope': 'token', 'chats': 8, 'mtp': 0, 'copies': 1, 'n': 64, 'prompt_tokens': 1024,
            'wall_ms': 512.0, 'step_ms': 'wall_ms * copies / prompt_tokens', 'accepted_tokens': 1,
            'tok_s': 'prompt_tokens * 1000 / wall_ms, all copies together',
            'repeats': 3, 'step_ms_min': 0.49, 'step_ms_max': 0.51, 'kernels': {}}}}
MEASURED_BASELINE_NOTES = (
    'tools/build_baseline.py writes this file from the engine log; numbers come from unprofiled runs',
    'launches, fences, launches_source, kernel_profile and merged are optional; prove needs the first two',
    'kernels may be {}; if present, calls (launches) and total_ms are per step of a decode-only profile and sum to less than step_ms',
    'merged buckets are not measured: their time is the share of the source stages, by launches; the registry derives it',
    'one baseline per model: a newer measurement replaces the file',
)


def _measured_baseline(base):
    if base['model_id'].startswith('ds41') or base['spec_id'] == 'w33_anchors':
        raise ValueError('DS41 keeps its own baseline checks')
    if set(base) != set(MEASURED_BASELINE_TEMPLATE):
        raise ValueError('measured baseline has missing or unknown fields')

    def sha(v):
        return isinstance(v, str) and len(v) == 64 and set(v) <= set('0123456789abcdef')

    ev = base['evidence']
    if (set(ev) != set(MEASURED_BASELINE_TEMPLATE['evidence']) or not ev['command'] or not ev['log'].startswith('/')
            or not sha(ev['log_sha256']) or not sha(ev['engine_sha256'])
            or not all(ev[k] and all(map(sha, ev[k].values())) for k in ('kernels_sha256', 'weights_sha256'))):
        raise ValueError('measured baseline lacks evidence')
    if not base['workloads']:
        raise ValueError('measured baseline has no workload')
    templates = {w['kind']: w for w in MEASURED_BASELINE_TEMPLATE['workloads'].values()}
    for name, wl in base['workloads'].items():
        want = templates[wl['kind']]
        optional = {'launches', 'fences', 'launches_source', 'kernel_profile', 'merged'} & set(want)
        if not set(want) - optional <= set(wl) <= set(want) or wl['scope'] != want['scope']:
            raise ValueError(f'{name}: missing or unknown fields')
        counts = ('chats', 'copies', 'n', 'prompt_tokens', 'repeats') + (
            ('decoded', 'steps') if wl['kind'] == 'decode' else ())
        zero_ok = ('mtp',) + (('drafted', 'accepted') if wl['kind'] == 'decode' else ())
        if (any(type(wl[k]) is not int or wl[k] < 1 for k in counts)
                or any(type(wl[k]) is not int or wl[k] < 0 for k in zero_ok)
                or not 1 <= wl['copies'] <= min(base['tp'], wl['chats'])):
            raise ValueError(f'{name}: invalid count')
        if any(type(wl[k]) not in (int, float) or not isfinite(wl[k]) or wl[k] <= 0
               for k in ('wall_ms', 'step_ms', 'accepted_tokens', 'tok_s', 'step_ms_min', 'step_ms_max')):
            raise ValueError(f'{name}: invalid timing')
        if wl['kind'] == 'decode':
            work, steps, per_step = wl['decoded'], wl['steps'], wl['decoded']/wl['steps']
            if wl['accepted'] > wl['drafted'] or (wl['drafted'] and not wl['mtp']):
                raise ValueError(f'{name}: inconsistent draft counts')
        else:
            work = steps = wl['prompt_tokens']
            per_step = 1
        expected = dict(step_ms=wl['wall_ms']*wl['copies']/steps, accepted_tokens=per_step, tok_s=work*1000/wl['wall_ms'])
        if (any(not isclose(wl[k], v, rel_tol=1e-9) for k, v in expected.items()) or per_step < 1
                or not wl['step_ms_min'] <= wl['step_ms'] <= wl['step_ms_max']):
            raise ValueError(f'{name}: derived numbers do not follow from the counters')
        for row in wl['kernels'].values():
            if (set(row) != {'calls', 'stages', 'total_ms', 'mri_stamped'} or type(row['calls']) is not int
                    or type(row['stages']) is not int or not 1 <= row['stages'] <= row['calls']
                    or not row['total_ms'] > 0 or row['mri_stamped'] is not True):
                raise ValueError(f'{name}: invalid kernel row')
        if fsum(r['total_ms'] for r in wl['kernels'].values()) >= wl['step_ms']:
            raise ValueError(f'{name}: kernel rows exceed the step')
        if wl['kernels'] and not (wl.get('kernel_profile') and set(wl['kernel_profile']) == {'n', 'steps', 'step_ms', 'note'}):
            raise ValueError(f'{name}: kernel rows need the profile they come from')
        packets = [k in wl for k in ('launches', 'fences', 'launches_source')]
        if any(packets) and (not all(packets) or not wl['launches_source'] or
                             any(type(wl[k]) is not int or wl[k] < 1 for k in ('launches', 'fences')) or
                             sum(r['calls'] for r in wl['kernels'].values()) > wl['launches']):
            raise ValueError(f'{name}: invalid packet count')
        merged_buckets(name, wl)


def merged_buckets(name, wl):
    """Buckets for fused kernels that do not exist in the measured engine: the source stages' time, shared out by launches."""
    out, taken = {}, {}
    for fused, m in wl.get('merged', {}).items():
        plan = m['plan']
        if (set(m) != {'source_calls', 'note', 'plan'} or not m['note'] or not m['source_calls'] or fused in wl['kernels'] or
                set(plan) != {'dispatches', 'grid', 'active_wgs', 'block_size', 'abi', 'min_hbm_bytes', 'min_ops_dp4a'}):
            raise ValueError(f'{name}: invalid merged bucket {fused}')
        for src, calls in m['source_calls'].items():
            taken[src] = taken.get(src, 0) + calls
            if type(calls) is not int or calls < 1 or taken[src] > wl['kernels'][src]['calls']:
                raise ValueError(f'{name}: merged buckets use more launches of {src} than there are')
        out[fused] = dict(calls=sum(m['source_calls'].values()), sources=sorted(m['source_calls']), derived=True, mri_stamped=True,
                          source_calls=m['source_calls'], plan=plan, note=m['note'],
                          total_ms=fsum(wl['kernels'][s]['total_ms']*c/wl['kernels'][s]['calls'] for s, c in m['source_calls'].items()))
        if not 1 <= plan['dispatches'] < out[fused]['calls']:
            raise ValueError(f'{name}: {fused} merges nothing')
    return out


def validate_baseline(base):
    """Check the derivation of the two supported v2 budgets before sealing."""
    if 'format' in base:
        if base['format'] != MEASURED_FORMAT:
            raise ValueError('unknown baseline format')
        return _measured_baseline(base)
    workloads = base['workloads']
    if set(workloads) != set(PROPOSAL_WORKLOADS):
        raise ValueError('baseline/workload schema mismatch')
    for wl in workloads.values():
        if not (wl['step_ms'] > 0 and wl['accepted_tokens'] >= 1):
            raise ValueError('invalid workload timing')
    tag = base['tag_mri_raw_m1_h128_w38']['median_sample']
    measured = {k['kernel']: k for k in tag['kernels']}
    arm = workloads['tag_h128_w38']
    if (arm['step_ms'], arm['launches']) != (tag['total_ms'], tag['total_calls']):
        raise ValueError('wrong TAG arm')
    for bucket in arm['kernels'].values():
        rows = [measured[key] for key in bucket['sources']]
        if (sum(k['calls'] for k in rows) != bucket['calls'] or
                not isclose(fsum(k['total_ms'] for k in rows), bucket['total_ms'], rel_tol=1e-14)):
            raise ValueError('inconsistent TAG bucket')
    legacy = workloads['legacy_indexed_token']
    contrast = legacy['step_ms'] - 1000/legacy['pre_switch_tok_s']
    if not isclose(contrast, legacy['kernels']['vj_ds41_idx_score_mx4']['total_ms'], rel_tol=1e-14):
        raise ValueError('inconsistent phase contrast')


def get_workload(baseline, workload):
    return baseline['workloads'][workload]


def extract_kernels(wl):
    return [dict(row, name=name, ms=row['total_ms'], us=row['total_ms'] * 1000)
            for name, row in wl['kernels'].items()]
