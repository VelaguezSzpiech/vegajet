"""Translate observed X-Ray shapes into exact Tier 1 bench filters."""
from __future__ import annotations

import json
import math
import re


# These benches implement the selector protocol. Other GPU operators may still
# run unfiltered through --op, but do not claim exact X-Ray coverage.
FILTER_OPERATORS = frozenset({'vm_ops', 'latent_attn', 'moe_iq'})


IQ_KEYS = ('type', 'k', 'rows', 'cols', 'experts', 'x_stride', 'split_x')


def iq_identity(shape):
    if any(type(shape.get(k)) is not int for k in IQ_KEYS[:-1]) or type(shape.get('split_x')) is not bool:
        return None
    if shape['x_stride'] != (4 * shape['cols'] if shape['split_x'] else 0):
        return None
    fixture = (shape['type'], shape['k'], shape['rows'], shape['cols'], shape['split_x'])
    if shape['experts'] == 32:
        if fixture[0] not in (16, 22) or fixture[1:] not in {
                (16, 512, 1536, False), (16, 512, 1536, True), (8, 37, 768, True)}:
            return None
    elif shape['experts'] != 512 or fixture not in {(16, 16, 512, 1536, False), (22, 16, 1536, 512, True)}:
        return None
    return {k: shape[k] for k in IQ_KEYS}


def iq_filter(shape):
    """Match descriptor geometry only. Expert IDs and input values are synthetic."""
    if not isinstance(shape, dict) or set(shape) - {'opcode', 'kernel', 'flags', 'M', *IQ_KEYS}:
        return None
    # The standalone kernel checks ExpertIndexed and ignores NonTemporalWeights.
    if (shape.get('opcode') != 'GemvIqPacked' or shape.get('kernel') != f"vj_vm_moe_iq_{shape.get('type')}"
            or type(shape.get('flags')) is not int or shape['flags'] not in (32768, 32769)
            or type(shape.get('M', 1)) is not int or shape.get('M', 1) != 1):
        return None
    return iq_identity(shape)


def shape_filter(shape):
    if not isinstance(shape, dict) or not shape:
        raise ValueError('Tier 1 shape must be a non-empty object')
    pairs = []
    for key, value in sorted(shape.items()):
        if not re.fullmatch(r'[a-z][a-z0-9_]*', key):
            raise ValueError(f'invalid Tier 1 shape field: {key!r}')
        if type(value) is bool:
            text = 'true' if value else 'false'
        elif type(value) is int or (type(value) is str and re.fullmatch(r'[A-Za-z0-9_.+-]+', value)):
            text = str(value)
        else:
            raise ValueError(f'invalid Tier 1 shape value for {key}')
        pairs.append(f'{key}={text}')
    return '--shape=' + ','.join(pairs)


def xray_shapes(path, supported_ops):
    data = json.loads(path.read_text(encoding='utf-8'))
    rows = data.get('shapes') if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError('X-Ray shapes JSON must contain a shapes array')
    ranked = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('X-Ray shape entry must be an object')
        op = row.get('op')
        if not isinstance(op, str) or op not in supported_ops or op not in FILTER_OPERATORS:
            continue
        shape = row.get('tier1_filter', row.get('shape'))
        if 'tier1_filter' in row and shape is None:
            continue  # X-Ray recognized the operator but could not certify a bench-native filter.
        if op == 'moe_iq':
            expected = iq_filter(row.get('shape'))
            if (row.get('granularity') != 'descriptor' or expected is None
                    or json.dumps(expected, sort_keys=True) != json.dumps(shape, sort_keys=True)):
                raise ValueError('unverified IQ fixture identity')
        flag = shape_filter(shape)
        # A latent-attention fixture also echoes the fixed dimensions and
        # compression ratio that the producer checked but did not pass as flags.
        raw = row.get('shape')
        if op == 'latent_attn' and 'tier1_filter' in row and isinstance(raw, dict) and isinstance(shape, dict):
            shape = {**shape, **{key: raw[key] for key in ('ratio', 'rank', 'rot', 'out_dim') if key in raw}}
        wasted = row.get('wasted_ms')
        if not isinstance(wasted, (int, float)) or isinstance(wasted, bool) or not math.isfinite(wasted) or wasted < 0:
            raise ValueError(f'invalid wasted_ms for Tier 1 op {op}')
        ranked.append((-wasted, op, flag, shape))
    if not ranked:
        raise ValueError('X-Ray report has no supported Tier 1 shape coverage')
    seen = {}
    selected = []
    for _, op, flag, shape in sorted(ranked, key=lambda row: row[:3]):
        key = (op, flag)
        if key in seen and json.dumps(shape, sort_keys=True) != seen[key]:
            raise ValueError(f'ambiguous Tier 1 shape encoding for {op}: {flag}')
        if key not in seen:
            seen[key] = json.dumps(shape, sort_keys=True)
            selected.append((op, flag, shape))
    return selected


def measured_shape(shapes, requested):
    """An exact selector must measure one fixture, not an empty or ambiguous set."""
    if not requested or len(shapes) != 1:
        return False
    row = shapes[0]
    return all(type(row.get(key)) is type(value) and row[key] == value for key, value in requested.items())


def measured_filter(shapes, flag, op=None):
    """For a user-provided bench flag, compare the emitted, canonical scalar values."""
    if not shapes or not flag.startswith('--shape='):
        return False
    requested = flag.removeprefix('--shape=').split(',')
    keys = [pair.partition('=')[0] for pair in requested]
    if len(set(keys)) != len(keys):
        return False
    if op == 'moe_iq':
        if len(shapes) != 1 or not isinstance(shapes[0], dict):
            return False
        if set(keys) != set(IQ_KEYS) or iq_identity(shapes[0]) is None:
            return False
    for row in shapes:
        measured = []
        for pair in requested:
            key, sep, _ = pair.partition('=')
            if not sep or key not in row:
                return False
            try:
                measured.append(shape_filter({key: row[key]}).removeprefix('--shape='))
            except ValueError:
                return False
        if requested != measured:
            return False
    return True
