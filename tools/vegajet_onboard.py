#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Inspect GGUF metadata and budget a full-residency tensor-parallel deployment.

card_gib is usable memory AFTER runtime reserves. Weights are evenly striped;
KV uses whole heads per rank (including replication), full attention on all
layers and packed payload bytes. This is not a measured allocator high-water mark.
"""
import argparse
import json
import re
import struct
from fractions import Fraction
from pathlib import Path

FORMATS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
           7: '?', 10: 'Q', 11: 'q', 12: 'd'}
KV = {'k8v4': 0.75, 'q8': 1, 'fp16': 2}
GIB = 1 << 30


def parse_gguf_header(path):
    """Return flat GGUF keys. Skip vocabulary and large arrays without loading them."""
    with Path(path).open('rb') as f:
        size = f.seek(0, 2)
        f.seek(0)

        def read(n):
            data = f.read(n)
            if len(data) != n:
                raise ValueError('truncated GGUF metadata')
            return data

        def skip(n):
            if n > size - f.tell():
                raise ValueError('truncated GGUF payload')
            f.seek(n, 1)

        def unpack(fmt):
            return struct.unpack('<' + fmt, read(struct.calcsize('<' + fmt)))

        def string(limit):
            n, = unpack('Q')
            if n > limit:
                raise ValueError('oversized GGUF key or metadata string')
            return read(n).decode('utf-8')

        def array(depth=0):
            if depth > 16:
                raise ValueError('excessive array nesting')
            kind, n = unpack('IQ')
            if kind in FORMATS:
                fmt = FORMATS[kind]
                if n <= 4096:
                    return list(unpack(str(n) + fmt))
                skip(n * struct.calcsize('<' + fmt))
            elif kind in (8, 9):
                if n > (size - f.tell()) // 8:
                    raise ValueError('invalid GGUF array length')
                for _ in range(n):
                    if kind == 8:
                        skip(unpack('Q')[0])
                    else:
                        array(depth + 1)
            else:
                raise ValueError(f'unknown array type {kind}')

        magic, version, tensors, count = unpack('4sIQQ')
        if magic != b'GGUF' or version not in (2, 3):
            raise ValueError('expected little-endian GGUF v2 or v3')
        if count > min(1_000_000, size // 13):
            raise ValueError('invalid metadata count')
        meta = dict(version=version, tensor_count=tensors, kv_count=count)
        for _ in range(count):
            key = string(65535)
            kind, = unpack('I')
            if kind in FORMATS:
                value, = unpack(FORMATS[kind])
            elif kind == 8:
                value = string(16 << 20)
            elif kind == 9:
                value = array()
            else:
                raise ValueError(f'unknown GGUF type {kind}')
            if value is not None:
                if key in meta:
                    raise ValueError(f'duplicate metadata key {key}')
                meta[key] = value
        return meta


def classify_architecture(meta):
    arch = meta['general.architecture']
    tag = re.sub('[^a-z0-9]', '', arch.lower())
    moe = bool(meta.get(arch + '.expert_count', 0)) or 'moe' in tag
    if tag.startswith(('qwen4', 'qwen35', 'qwen3next')):
        family = 'qwen4/gdn'
    elif tag.startswith(('hy41', 'hunyuan', 'hy4')):
        family = 'hy41/engram'
    elif tag.startswith(('mistral', 'nemochonk', 'mixtral')):
        family = 'mistral-nano/moe'
    elif tag.startswith(('deepseek', 'ds41')):
        family = 'deepseek/mla'
    else:
        family = 'generic-moe' if moe else 'generic-dense'
    missing = []
    if family.startswith('generic'):
        missing = ['attention, RoPE and KV layout',
                   'expert router and grouped GEMM' if moe else 'dense gated MLP',
                   'normalization and residual fusion']
    elif family == 'mistral-nano/moe' and not moe:
        missing = ['dense MLP in place of routed experts']
    return {'architecture': arch, 'family': family,
            'inherited': ['VrMem1 thermal guard', 'INT8 BAR0', 'SuffixTrie',
                          'Quest 1M', 'shared sampler/reasoning'],
            'missing_kernels': [{'rank': i, 'kernel': k} for i, k in enumerate(missing, 1)]}


def plan_vram(meta, weight_bytes, num_cards=3, card_gib=30.2, kv_bytes_per_elem=0.75,
              *, chats=None, ctx=None):
    """Compute exact integer bounds under the full-KV model in the module docstring."""
    def positive(n, key):
        if type(n) is not int or n <= 0:
            raise ValueError(f'expected positive integer: {key}')
        return n

    def ceildiv(n, d):
        return -(-n // d)

    arch = meta['general.architecture']
    def field(name, default=None):
        return positive(meta.get(arch + '.' + name, default), name)

    if meta.get('split.count', 1) != 1:
        raise ValueError('single-shard size is insufficient; use a merged GGUF')
    positive(num_cards, 'cards')
    if type(weight_bytes) is not int or weight_bytes < 0:
        raise ValueError('invalid weight size')
    capacity = int(Fraction(str(card_gib)) * GIB)
    width = Fraction(str(kv_bytes_per_elem))
    if capacity <= 0 or width <= 0:
        raise ValueError('memory and KV width must be positive')
    layers = field('block_count')
    heads = field('attention.head_count')
    raw_kv = meta.get(arch + '.attention.head_count_kv', heads)
    embedding = field('embedding_length')
    native = field('context_length')
    if embedding % heads and arch + '.attention.key_length' not in meta:
        raise ValueError('cannot infer integral attention head width')
    key = field('attention.key_length', embedding // heads)
    value = field('attention.value_length', key)
    if isinstance(raw_kv, list) and raw_kv and all(type(x) is int and x >= 0 for x in raw_kv):
        kv_heads_total_per_card = sum(ceildiv(x, num_cards) for x in raw_kv if x > 0)
        if kv_heads_total_per_card <= 0:
            raise ValueError('expected positive integer: attention.head_count_kv')
        per_token = ceildiv(kv_heads_total_per_card * (key + value) * width, 1)
    else:
        kv_heads = positive(raw_kv, 'attention.head_count_kv')
        per_token = ceildiv(layers * ceildiv(kv_heads, num_cards) * (key + value) * width, 1)
    remaining = capacity - ceildiv(weight_bytes, num_cards)

    def preset(n):
        limit = min(native, max(0, remaining) // (n * per_token))
        length = limit // 1024 * 1024
        return {'chats': n, 'ctx': length, 'feasible': length > 0}

    report = {'cards': num_cards, 'weight_bytes': weight_bytes, 'card_gib': card_gib,
              'native_ctx': native, 'kv_bytes_per_token_per_card': per_token,
              'free_bytes_per_card': remaining, 'single': preset(1),
              'swarm': {str(n): preset(n) for n in (10, 30)},
              'assumptions': 'Net usable card budget; balanced weights, full KV, whole heads, no offload or allocation overhead.'}
    if chats is not None or ctx is not None:
        n = positive(1 if chats is None else chats, 'chats')
        length = preset(n)['ctx'] if ctx is None else positive(ctx, 'ctx')
        spare = remaining - n * length * per_token
        report['requested'] = {'chats': n, 'ctx': length, 'spare_bytes_per_card': spare,
                               'feasible': 0 < length <= native and spare >= 0}
    return report


def onboard(name, out, meta, plan, family):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
        raise ValueError('invalid model ID')
    slots = next((p for p in [plan['swarm']['30'], plan['swarm']['10'], plan['single']]
                  if p['feasible']), None)
    if not slots:
        raise ValueError('no viable 1024-token slot; revise placement before onboarding')
    entry = {name: {'model_id': name, 'title': meta.get('general.name', name),
                    'status': 'experimental', 'disk_gb': (plan['weight_bytes'] + 10**9 - 1) // 10**9,
                    'max_ctx': slots['ctx'], 'max_chats': slots['chats'], 'files': [],
                    'family': family, 'note': 'Local GGUF; validate placement and parity before serving.'}}
    profile = {'engine': name, 'repo_dir': '.', 'cards': '0,1,2',
               'base_spec': 'KV_FORMAT=k8v4', 'direction': 'higher', 'reps': 3,
               'regimes': {'single': plan['single'], 'swarm': {**slots, 'concurrency': slots['chats']}}}
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in [('engine_entry.json', entry), ('climb_profile.json', profile)]:
        (out / filename).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    return ['Verify GGUF checksum, tokenizer, chat template and native context against the reference.',
            f'Merge engine_entry.json into engines/engines.json; bind local weights and register the {family} runner.',
            'Map tensors, implement ranked kernel gaps, and check TP splits and actual KV/workspace allocation.',
            'Run the CPU reference and strict gate on each HSACO before device bring-up.',
            'Capture 640 greedy token comparisons and mean KL at identical prefixes; run tool and three needle probes.',
            'Run tools/vegajet_verify.py --input results.json; require PASS before benchmarking.',
            f'From the repository root run vj climb-init {name} --profile climb_profile.json (use the output directory prefix if needed).',
            'Measure single and feasible swarm baselines; record peak memory and thermal headroom.']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan')
    onboard_cmd = sub.add_parser('onboard')
    for cmd in (plan, onboard_cmd):
        cmd.add_argument('gguf', type=Path)
        cmd.add_argument('--json', action='store_true')
    plan.add_argument('--cards', type=int, default=3)
    plan.add_argument('--card-gib', type=float, default=30.2)
    plan.add_argument('--chats', type=int)
    plan.add_argument('--ctx', type=int)
    plan.add_argument('--kv-format', choices=KV, default='k8v4')
    onboard_cmd.add_argument('--name', required=True)
    onboard_cmd.add_argument('--out-dir', type=Path, default=Path('.'))
    args = parser.parse_args()
    try:
        meta = parse_gguf_header(args.gguf)
        result = classify_architecture(meta)
        options = {}
        if args.command == 'plan':
            options = dict(num_cards=args.cards, card_gib=args.card_gib, chats=args.chats,
                           ctx=args.ctx, kv_bytes_per_elem=KV[args.kv_format])
        result.update(plan_vram(meta, args.gguf.stat().st_size, **options))
        result['kv_format'] = getattr(args, 'kv_format', 'k8v4')
        if args.command == 'onboard':
            result['day_0'] = onboard(args.name, args.out_dir, meta, result, result['family'])
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        checklist = result.pop('day_0', [])
        for key, value in result.items():
            print(f'{key}: {value}')
        if checklist:
            print('Day-0 bring-up checklist')
            for i, step in enumerate(checklist, 1):
                print(f'{i}. {step}')


if __name__ == '__main__':
    main()
