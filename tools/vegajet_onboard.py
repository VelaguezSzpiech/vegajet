#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Inspect GGUF metadata and budget a full-residency tensor-parallel deployment.

card_gib is usable memory AFTER runtime reserves. HY4.1 uses a calibrated TP3
arena screen. For generic models weights are assumed evenly striped;
KV uses whole heads per rank (including replication), full attention on all
layers and packed payload bytes. This is not a measured allocator high-water mark.
"""
import argparse
import hashlib
import json
import re
import struct
from fractions import Fraction
from pathlib import Path

if __package__:
    from .gguf_slice import GGUFError, tensor_nbytes
else:
    from gguf_slice import GGUFError, tensor_nbytes

FORMATS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
           7: '?', 10: 'Q', 11: 'q', 12: 'd'}
KV = {'k8v4': 0.75, 'q8': 1, 'fp16': 2}
GIB = 1 << 30


def parse_gguf_header(path, *, directory=None):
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
        seen = set(meta)
        for _ in range(count):
            key = string(65535)
            if key in seen:
                raise ValueError(f'duplicate metadata key {key}')
            seen.add(key)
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
                meta[key] = value
            elif key.startswith('split.') or key.endswith(('.head_count', '.head_count_kv')):
                raise ValueError(f'invalid GGUF field {key}')
        if directory is not None:
            start = f.tell()
            alignment = meta.get('general.alignment', 32)
            if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
                raise ValueError('invalid GGUF alignment')
            if tensors > min(1_000_000, (size - start) // 32):
                raise ValueError('invalid tensor count')
            names, offsets = {}, set()
            for _ in range(tensors):
                name = string(65535)
                dims, = unpack('I')
                if not name or name in names or not 1 <= dims <= 4:
                    raise ValueError(f'invalid or duplicate tensor {name}')
                shape = unpack(str(dims) + 'Q')
                kind, offset = unpack('IQ')
                if not all(shape) or offset % alignment or offset in offsets:
                    raise ValueError(f'invalid GGUF tensor layout: {name}')
                names[name] = (shape, kind, offset)
                offsets.add(offset)
            end = f.tell()
            payload = size - ((end + alignment - 1) // alignment * alignment)
            limit = payload
            for name, (shape, kind, offset) in sorted(names.items(), key=lambda item: -item[1][2]):
                try:
                    length = tensor_nbytes(shape, kind)
                except GGUFError as exc:
                    raise ValueError(f'{name}: {exc}') from exc
                if offset + length > limit:
                    raise ValueError(f'truncated or overlapping GGUF tensor payload: {name}')
                limit = offset
            f.seek(start)
            digest = hashlib.sha256()
            while f.tell() < end:
                digest.update(read(min(end - f.tell(), 65536)))
            directory.update(names=names, payload=payload, size=size, layout=digest.hexdigest())
        return meta


def load_gguf(path):
    """Resolve any numbered shard to an ordered set; never infer membership by glob."""
    path = Path(path)
    match = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf', path.name)
    count = int(match[3]) if match else 1
    if match and not 1 <= int(match[2]) <= count:
        raise ValueError('invalid GGUF shard number')
    shards, seen = [], set()
    for i in range(count):
        part = path.with_name(f'{match[1]}-{i+1:05d}-of-{count:05d}.gguf') if match else path
        directory = {}
        meta = parse_gguf_header(part, directory=directory)
        if not i:
            first = meta
        for key, expected in [('split.count', count), ('split.no', i)]:
            actual = meta.get(key, expected if count == 1 else None)
            if type(actual) is not int or actual != expected:
                raise ValueError(f'{part.name}: {key} disagrees with shard filename or order')
        if count > 1 and not directory['names']:
            raise ValueError(f'{part.name}: empty GGUF shard')
        total = meta.get('split.tensors.count')
        if (count > 1 or total is not None) and (type(total) is not int or total != first.get('split.tensors.count')):
            raise ValueError(f'{part.name}: inconsistent split.tensors.count')
        for key in (meta.keys() & first.keys()) - {'split.no', 'kv_count', 'tensor_count'}:
            if meta[key] != first[key]:
                raise ValueError(f'{part.name}: inconsistent {key}')
        if seen.intersection(directory['names']):
            raise ValueError(f'{part.name}: duplicate tensor across shards')
        seen.update(directory['names'])
        shards.append(dict(directory, name=part.name))
    if first.get('split.tensors.count', len(seen)) != len(seen):
        raise ValueError('aggregate tensor count disagrees with split.tensors.count')
    return first, shards


def classify_architecture(meta):
    arch = meta['general.architecture']
    tag = re.sub('[^a-z0-9]', '', arch.lower())
    moe = bool(meta.get(arch + '.expert_count', 0)) or 'moe' in tag
    if tag.startswith(('qwen4', 'qwen35', 'qwen3next')):
        family = 'qwen4/gdn'
    elif tag.startswith(('hy41', 'hunyuan', 'hy4', 'hyv4flash')):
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


# TP3 bab54646, December 29 campaign ROOM counters after attaching prefill.
# Index by context regime, not filename. These are arena allocations, NOT device peaks.
HY_SHORT = 262144
HY_NATIVE = 1048576
HY_ANCHORS = {
    HY_SHORT: ('q8', (28554136576, 28487334144, 28455893248)),
    HY_NATIVE: ('q5', (32010937344, 31944134912, 31912694016)),
}
HY_BUDGET = (30772 - 200) << 20


def hy_cache(ctx, fmt):
    """Per-slot bytes on every rank (hy41_far, hy41_step, hy41_rows_step)."""
    def align(n):
        return (n + 255) // 256 * 256

    record = {'q8': 2376, 'q5': 1608}[fmt]
    pools = (ctx + 3) // 4
    mirrored = min(pools, 190464 // 4)
    tiles = mirrored + (pools - mirrored + 2) // 3
    packed = 12 * align(max(0, pools - 512) * record)
    index = 12 * (align(tiles * 512) + align(tiles * 144))
    local = 30 * 1024 * 1152 + 12 * (515 * 4608 + 64 * 512) + 2 * 4608
    return dict(record_bytes=record, index_tiles=tiles, replicated_packed_bytes=packed,
                index_bytes=index, local_bytes=local, private_bytes=packed + index + local)


def plan_hy41(meta, shards, cards, card_gib, chats, ctx, kv_format):
    # The calibration includes repacks and draft/workspace allocations. Don't
    # transfer it to another quant. Hash tensor descriptors, not model contents.
    expected = {'block_count': 42, 'embedding_length': 3072, 'context_length': HY_NATIVE,
                'attention.indexer.kpool': 4, 'attention.sliding_window': 512,
                'attention.head_count_kv': 1, 'attention.key_length': 576,
                'attention.value_length': 512, 'attention.indexer.key_length': 128,
                'attention.head_count': [32 if i == 0 or i % 4 == 1 else 64 for i in range(42)],
                'attention.indexer.types': [i == 0 or i % 4 == 1 for i in range(42)],
                'attention.indexer.top_k': 2048, 'ple.layers': [1, 11, 21, 31]}
    if (cards != 3 or kv_format not in (None, 'q5', 'q8') or not shards or len(shards) != 2 or
            any(meta.get('hy_v4_flash.' + k) != v for k, v in expected.items()) or
            shards[0]['layout'] != '888f19b13529df0a82ab14d5a439325de71f0e80b8dcb2697da1e7fc41477e78' or
            shards[0]['payload'] != 72232661312 or
            shards[1]['names'] != {'per_layer_token_embd.weight': ((96, 660006416, 1, 1), 20, 0)} or
            shards[1]['payload'] != 660006416 * 54):
        raise ValueError('HY4.1 calibration requires TP3 IQ3_S + separate IQ4_NL Engram and q8/q5 cache')
    budget = min(HY_BUDGET, int(Fraction(str(card_gib)) * GIB))
    if budget <= 0 or (chats is not None and chats <= 0) or (ctx is not None and ctx <= 0):
        raise ValueError('expected positive memory, slots and context')

    def estimate(n, length):
        # Freeze the shared prefill/scratch set at the upper end of each
        # regime. Short launches include the extra FP32 router copies.
        anchor = HY_SHORT if length <= HY_SHORT else HY_NATIVE
        default, taken = HY_ANCHORS[anchor]
        fmt = kv_format or default
        cache = hy_cache(length, fmt)
        base = hy_cache(anchor, default)['private_bytes']
        shared = [x - base for x in taken]
        need = [x + n * cache['private_bytes'] for x in shared]
        spare = budget - max(need)
        valid_ctx = 2048 <= length <= HY_NATIVE and length % 128 == 0
        fits = spare >= 0 and valid_ctx
        return dict(chats=n, active_slots=n, ctx=length, ctx_per_slot=length,
                    kv_format=fmt, cache_per_slot_per_rank=cache, anchor_ctx=anchor,
                    shared_bytes_per_rank=shared, arena_bytes_per_rank=need,
                    spare_bytes_per_card=spare, context_supported=valid_ctx, memory_fits=fits,
                    feasible=fits and n == 1 and fmt == default)

    single = estimate(1, HY_NATIVE)
    if not single['feasible'] and kv_format != 'q5':
        single = estimate(1, HY_SHORT)
    report = dict(cards=cards, card_gib=budget / GIB, budget_bytes_per_rank=budget,
                  weight_bytes=shards[0]['size'], host_engram_bytes=shards[1]['payload'],
                  host_engram_shard_bytes=shards[1]['size'], native_ctx=HY_NATIVE,
                  single=single, swarm={str(n): estimate(n, HY_SHORT) for n in (2, 4, 8, 10, 30)},
                  assumptions='TP3 arena estimate, capped at 30772 MiB less 200 MiB reserve. '
                  'Host IQ4_NL Engram is file-backed, not GPU resident. Shared weights, draft and '
                  'scratch; replicated packed cache. No device peak, host fit or concurrency proof. '
                  'Multiple slots and non-default precision are projections only.')
    if chats is not None or ctx is not None:
        report['requested'] = estimate(chats or 1, ctx or single['ctx'])
    return report


def plan_vram(meta, weight_bytes, num_cards=3, card_gib=30.2, kv_bytes_per_elem=0.75,
              *, chats=None, ctx=None, shards=None, kv_format=None):
    """Use the calibrated HY4.1 arena or the generic full-KV model above."""
    def positive(n, key):
        if type(n) is not int or n <= 0:
            raise ValueError(f'expected positive integer: {key}')
        return n

    def ceildiv(n, d):
        return -(-n // d)

    arch = meta['general.architecture']
    def field(name, default=None):
        return positive(meta.get(arch + '.' + name, default), name)

    if meta.get('split.count', 1) != 1 and (not shards or len(shards) != meta['split.count'] or
                                           sum(s['size'] for s in shards) != weight_bytes):
        raise ValueError('expected complete split GGUF set')
    positive(num_cards, 'cards')
    if type(weight_bytes) is not int or weight_bytes < 0:
        raise ValueError('invalid weight size')
    if arch == 'hy_v4_flash':
        return plan_hy41(meta, shards, num_cards, card_gib, chats, ctx, kv_format)
    if kv_format is not None and kv_format not in KV:
        raise ValueError('q5 packed records require HY4.1')
    capacity = int(Fraction(str(card_gib)) * GIB)
    width = Fraction(str(KV.get(kv_format, kv_bytes_per_elem)))
    if capacity <= 0 or width <= 0:
        raise ValueError('memory and KV width must be positive')
    layers = field('block_count')
    embedding = field('embedding_length')
    native = field('context_length')
    heads = meta[arch + '.attention.head_count']
    raw_kv = meta.get(arch + '.attention.head_count_kv', heads)
    arrays = isinstance(heads, list) or isinstance(raw_kv, list)
    for counts in (heads, raw_kv):
        if isinstance(counts, list):
            if len(counts) != layers or any(type(x) is not int or x < 0 for x in counts):
                raise ValueError('invalid per-layer attention head counts')
        else:
            positive(counts, 'attention head count')
    elems = 0
    for i in range(layers if arrays else 1):
        h = heads[i] if isinstance(heads, list) else heads
        kv = raw_kv[i] if isinstance(raw_kv, list) else raw_kv
        if not kv:
            continue
        if not h or (embedding % h and arch + '.attention.key_length' not in meta):
            raise ValueError('cannot infer integral attention head width')
        key = field('attention.key_length', embedding // h)
        value = field('attention.value_length', key)
        elems += ceildiv(kv, num_cards) * (key + value)
    per_token = ceildiv(positive(elems, 'KV elements') * (1 if arrays else layers) * width, 1)
    remaining = capacity - ceildiv(weight_bytes, num_cards)

    def preset(n):
        limit = min(native, max(0, remaining) // (n * per_token))
        length = limit // 1024 * 1024
        return {'chats': n, 'active_slots': n, 'ctx': length, 'ctx_per_slot': length,
                'feasible': length > 0}

    report = {'cards': num_cards, 'weight_bytes': weight_bytes, 'card_gib': card_gib,
              'native_ctx': native, 'kv_bytes_per_token_per_card': per_token,
              'free_bytes_per_card': remaining, 'single': preset(1),
              'swarm': {str(n): preset(n) for n in (10, 30)},
              'assumptions': 'Net usable card budget; balanced weights, full KV, whole heads, no offload or allocation overhead.'}
    if chats is not None or ctx is not None:
        n = positive(1 if chats is None else chats, 'chats')
        length = preset(n)['ctx'] if ctx is None else positive(ctx, 'ctx')
        spare = remaining - n * length * per_token
        report['requested'] = {'chats': n, 'active_slots': n, 'ctx': length, 'ctx_per_slot': length,
                               'spare_bytes_per_card': spare, 'feasible': 0 < length <= native and spare >= 0}
    return report


def onboard(name, out, meta, plan, family):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
        raise ValueError('invalid model ID')
    slots = next((p for p in [plan['swarm']['30'], plan['swarm']['10'], plan['single']]
                  if p['feasible']), None)
    if not slots:
        raise ValueError('no viable slot; revise placement before onboarding')
    disk = plan.get('disk_bytes', plan['weight_bytes'] + plan.get('host_engram_shard_bytes', 0))
    entry = {name: {'model_id': name, 'title': meta.get('general.name', name),
                    'status': 'experimental', 'disk_gb': (disk + 10**9 - 1) // 10**9,
                    'max_ctx': slots['ctx'], 'max_chats': slots['chats'], 'files': [],
                    'family': family, 'note': 'Local GGUF; validate placement and parity before serving.'}}
    entry[name].update(active_slots=slots['chats'], ctx_per_slot=slots['ctx'],
                       parked_sessions=None, http_clients=None)
    if len(plan.get('shards', [])) > 1:
        entry[name]['gguf_shards'] = [s['name'] for s in plan['shards']]
    if 'host_engram_bytes' in plan:
        entry[name].update(parked_sessions=0, host_engram_bytes=plan['host_engram_bytes'])
    profile = {'engine': name, 'repo_dir': '.', 'cards': '0,1,2',
               'base_spec': 'KV_FORMAT=' + slots.get('kv_format', plan.get('kv_format', 'k8v4')),
               'direction': 'higher', 'reps': 3,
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
    plan.add_argument('--chats', '--slots', type=int, help='independent active slots, not HTTP clients')
    plan.add_argument('--ctx', type=int)
    plan.add_argument('--kv-format', choices=[*KV, 'q5'])
    onboard_cmd.add_argument('--name', required=True)
    onboard_cmd.add_argument('--out-dir', type=Path, default=Path('.'))
    args = parser.parse_args()
    try:
        meta, shards = load_gguf(args.gguf)
        result = classify_architecture(meta)
        disk = sum(s['size'] for s in shards)
        result.update(disk_bytes=disk, tensor_count=sum(len(s['names']) for s in shards),
                      shards=[dict(index=i, name=s['name'], bytes=s['size'], tensors=len(s['names']))
                              for i, s in enumerate(shards)])
        options = {}
        if args.command == 'plan':
            options = dict(num_cards=args.cards, card_gib=args.card_gib, chats=args.chats,
                           ctx=args.ctx, kv_format=args.kv_format)
        result.update(plan_vram(meta, disk, shards=shards, **options))
        selected = result.get('requested', result['single'])
        result['kv_format'] = selected.get('kv_format', options.get('kv_format') or 'k8v4')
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
