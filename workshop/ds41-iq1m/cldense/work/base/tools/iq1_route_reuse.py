#!/usr/bin/env python3
"""Count expert multiplicities in contiguous M6 windows, never across segments.

Input: all.trace (step layer id*6), segments (name first count), and the
GGUF header inventory (layer:gu_type/down_type). No placement assumptions:
counts are per expert, not per cache phase, and are not GPU timings.
"""
import argparse
from collections import Counter
from pathlib import Path


def inventory(path):
    result = {}
    for item in path.read_text().split():
        layer, pair = item.split(':')
        layer = int(layer)
        gu, down = map(int, pair.split('/'))
        if layer in result or min(gu, down) <= 0:
            raise ValueError(f'bad inventory: {item}')
        result[layer] = gu, down
    if set(result) != set(range(40)):
        raise ValueError('incomplete layer inventory')
    return result


def routes(stream, step):
    for layer in range(40):
        fields = list(map(int, stream.readline().split()))
        ids = fields[2:]
        if (fields[:2] != [step, layer] or len(ids) != 6 or len(set(ids)) != 6
                or min(ids) < 0 or max(ids) >= 384):
            raise ValueError(f'invalid route at step {step}, layer {layer}')
        yield ids


def placement(path):
    resident = {}
    for line in path.read_text().splitlines():
        layer, expert, size, hot = map(int, line.split())
        key = layer, expert
        if (key in resident or not 0 <= layer < 40 or not 0 <= expert < 384
                or size <= 0 or hot not in (0, 1)):
            raise ValueError(f'bad placement: {line}')
        resident[key] = hot
    if len(resident) != 40*384:
        raise ValueError('incomplete placement')
    return resident


def phase_changes(rows, layer, resident):
    # Compare empty and fully primed caches, not a prediction of actual hits.
    # Resident tasks precede promoted ones on ties. In each output row a
    # singleton's token sort is immaterial, so only multiplicities matter.
    count = Counter(e for ids in rows for e in ids)
    stats = Counter()
    for ids in rows:
        hot = [e for e in ids if resident[layer, e]]
        cold = [e for e in ids if not resident[layer, e]]
        if hot and cold:
            # Promotion interleaves phases iff some cold task strictly outranks
            # some hot task. Even with no interleaving the FMA boundary moves.
            reorder = max(map(count.get, cold)) > min(map(count.get, hot))
            stats['reordered' if reorder else 'boundary_only'] += 1
    return stats


def report(trace, segments, types, resident=None):
    last = None
    seen = set()
    for line in segments:
        name, first, length = line.split()
        first, length = int(first), int(length)
        if name in seen or length <= 0 or (last is not None and first != last):
            raise ValueError(f'invalid segment {name}')
        seen.add(name)
        last = first + length
        if name == 'time':  # timing-only rows have no route records
            continue
        hist = {op: Counter() for op in ('gu', 'down')}
        counts = [Counter() for _ in range(40)]
        rows = [[] for _ in range(40)]
        changes = Counter()
        for i in range(length):
            for layer, ids in enumerate(routes(trace, first+i)):
                counts[layer].update(ids)
                rows[layer].append(ids)
            if i % 6 != 5:
                continue
            for layer, counter in enumerate(counts):
                for op, fmt in zip(hist, types[layer]):
                    if fmt == 19:
                        hist[op].update(counter.values())
                if resident is not None and types[layer][1] in (19, 17, 29):
                    changes.update(phase_changes(rows[layer], layer, resident))
                rows[layer].clear()
                counter.clear()
        windows = length // 6
        for idx, (op, h) in enumerate(hist.items()):
            layers = sum(pair[idx] == 19 for pair in types.values())
            if not windows or not layers or sum(k*n for k, n in h.items()) != windows*layers*36:
                raise ValueError(f'missing slots: {name} {op}')
            passes = [sum(((k+w-1)//w)*n for k, n in h.items()) for w in (2, 3, 6)]
            print(name, op, 'windows', windows, 'unused_tail', length % 6, 'layers', layers,
                  'tasks_1_to_6', *(h[k] for k in range(1, 7)),
                  'passes_2_3_6_per_step', *(f'{p/windows:.3f}' for p in passes))
        if resident is not None:
            sites = sum(d in (19, 17, 29) for _, d in types.values())
            print(name, 'grouped_down_row_layers', sites*windows*6,
                  'empty_vs_primed_reordered', changes['reordered'],
                  'boundary_only', changes['boundary_only'])
    if not seen or trace.read().strip():
        raise ValueError('empty segments or unconsumed routes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('trace', 'segments', 'types'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--place', type=Path, help='also classify grouped Down phase boundaries')
    args = parser.parse_args()
    with args.trace.open() as trace, args.segments.open() as segments:
        report(trace, segments, inventory(args.types), placement(args.place) if args.place else None)
    print('PASS complete route trace')
