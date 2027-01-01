#!/usr/bin/env python3
"""Read-only precheck for replaying a placement under a sealed RAM model.

Does not modify the model or certify fit. The placement reports aggregate
expert bytes, not slab overhead or host registration padding.
"""
import argparse
import json
from pathlib import Path


def check(spec, lines):
    n, experts = spec['layers'], spec['experts']
    sizes = spec['expert_bytes_by_layer']
    if len(sizes) != n:
        raise ValueError('incomplete model')
    actual = [None]*n
    count = [0]*n
    seen = set()
    for line in lines:
        l, e, size, hot = map(int, line.split())
        if not (0 <= l < n and 0 <= e < experts and size > 0 and hot in (0, 1)):
            raise ValueError(f'invalid placement entry: {line}')
        if (l, e) in seen or actual[l] not in (None, size):
            raise ValueError(f'duplicate or inconsistent entry: {line}')
        seen.add((l, e))
        actual[l] = size
        count[l] += hot
    if len(seen) != n*experts:
        raise ValueError('incomplete placement')
    mismatch = []
    for i, (model, placed) in enumerate(zip(sizes, actual)):
        if model != placed:
            mismatch.append(i)
            print(f'layer={i} spec={model} placement={placed} hot_count={count[i]}')
    for label, values in [('spec', sizes), ('placement', actual)]:
        hot = sum(b*c for b, c in zip(values, count))
        cold = sum(values)*experts-hot
        print(f'{label} hot_bytes={hot} cold_bytes={cold}')
    print(f'mismatched_layers={len(mismatch)}/{n}')
    return int(bool(mismatch))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('placement', type=Path)
    args = parser.parse_args()
    with args.placement.open() as stream:
        raise SystemExit(check(json.loads(args.spec.read_text()), stream))
