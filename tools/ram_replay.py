#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Build permanent TP placement from calibration counts. Replay a separate trace."""
import argparse
import collections
import itertools
import re


def sizes(path):
    bits16 = dict(IQ1_S=25, IQ1_M=28, IQ2_XXS=33, IQ2_XS=37, IQ2_S=41)
    layers = collections.defaultdict(dict)
    with open(path) as f:
        for line in f:
            m = re.match(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight: (\S+)', line)
            if m:
                layers[int(m[1])][m[2]] = bits16[m[3]] * 2304 * 5120 // 128
    if len(layers) != 40 or any(len(layers[i]) != 3 for i in range(40)):
        raise ValueError('incomplete allocation')
    return [sum(layers[i].values()) for i in range(40)]


def placement(weights, counts, capacity):
    # Strata-style popularity ranking. Each hit saves the blob's own byte
    # cost, so saved traffic per permanent byte is proportional to uses.
    hot = set()
    for key in sorted(weights, key=lambda k: (-counts[k], k)):
        if weights[key] <= capacity:
            hot.add(key)
            capacity -= weights[key]
    return hot


def rows(lines, weights):
    prev = (-1, -1)
    for line in lines:
        step, layer, *ids = map(int, line.split())
        keys = [(layer, e) for e in ids]
        if (step < 0 or (step, layer) < prev or not keys or len(set(keys)) != len(keys)
                or any(k not in weights for k in keys)):
            raise ValueError('invalid or out of order route')
        prev = step, layer
        yield prev, keys


def replay(trace, weights, hot, slots, split, rates):
    # One synchronized cache slot per cold expert per rank, same order on all
    # ranks. No optimistic overlap across layers. Rates in decimal GB/s.
    cache = collections.OrderedDict()
    requests = misses = total = steps = 0
    link_ms = 0.0
    prev = None
    for (step, _), group in itertools.groupby(rows(trace, weights), lambda row: row[0]):
        steps += step != prev
        prev = step
        keys = dict.fromkeys(k for _, ids in group for k in ids)
        requests += len(keys)
        active = set()
        load = [0, 0, 0]
        for key in keys:
            if key in hot:
                continue
            if key not in cache:
                if len(cache) == slots:
                    victim = next((k for k in cache if k not in active), None)
                    if victim is None:
                        raise ValueError('union exceeds slot count; split batch')
                    del cache[victim]
                misses += 1
                n = weights[key]
                total += n
                parts = split[::-1] if key[1] % 2 else split
                for i, part in enumerate(parts):
                    load[i] += n * part / sum(parts)
                cache[key] = None
            cache.move_to_end(key)
            active.add(key)
        link_ms += max(b / (r * 1e6) for b, r in zip(load, rates))
    if not steps:
        raise ValueError('empty trace')
    return dict(steps=steps, requests=requests, misses=misses, hit=1-misses/requests,
                MB_step=total/steps/1e6, transfer_ms_step=link_ms/steps)


def calibration(paths, weights):
    # One dense file per domain, pooled by token. Never silently accept a
    # partial domain, or reuse its held-out trace as a calibration file.
    pooled = collections.Counter()
    for path in paths:
        counts = {}
        with open(path) as f:
            for line in f:
                layer, expert, count = map(int, line.split())
                key = layer, expert
                if key in counts or key not in weights or count < 0:
                    raise ValueError('invalid counts')
                counts[key] = count
        if counts.keys() != weights.keys() or not sum(counts.values()):
            raise ValueError('missing domain counts')
        pooled.update(counts)
    return pooled


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('allocation')
    p.add_argument('counts')
    p.add_argument('output')
    p.add_argument('--also-counts', action='append', default=[], help='additional calibration domain; repeatable')
    p.add_argument('--trace', action='append', default=[], help='held-out domain, new cache per trace; repeatable')
    p.add_argument('--rolling', type=int, default=0, help='extra symmetric KV slots/rank, short context only')
    p.add_argument('--gib', type=float, required=True, help='permanent aggregate after reserving slots')
    p.add_argument('--slots', type=int, default=36)
    a = p.parse_args()
    weights = {(l, e): n for l, n in enumerate(sizes(a.allocation)) for e in range(384)}
    counts = calibration([a.counts]+a.also_counts, weights)
    if a.gib < 0 or a.slots < 1 or a.rolling < 0:
        raise ValueError('invalid capacity')
    hot = placement(weights, counts, int(a.gib * 2**30))
    with open(a.output, 'w') as f:
        for (l, e), n in weights.items():
            print(l, e, n, int((l, e) in hot), file=f)
    print('DERIVED permanent experts', len(hot), 'cold bytes', sum(weights[k] for k in weights.keys()-hot))
    cases = [('ordinary', a.slots, hot)]
    if a.rolling:
        # Compare with fixed loans at the same per-rank capacity. Alternate
        # cuts by ID; all three shards must fit. Neither frees host RAM.
        cap = [a.rolling * max(weights.values()) * b // 9 for b in (4, 2, 4)]
        print('DERIVED loan bytes per rank (check actual KV tails)', cap)
        fixed = hot.copy()
        for k in sorted(weights.keys()-hot, key=lambda x: (-counts[x], x)):
            req = [weights[k]*b//9 for b in ((3, 2, 4) if k[1]%2 else (4, 2, 3))]
            if all(n <= c for n, c in zip(req, cap)):
                cap = [c-n for n, c in zip(req, cap)]
                fixed.add(k)
        cases.extend([('fixed', a.slots, fixed), ('rolling', a.slots+a.rolling, hot)])
    for domain, path in enumerate(a.trace):
        for label, slots, resident in cases:
            with open(path) as f:
                print('DERIVED domain', domain, label, replay(f, weights, resident, slots, (4, 2, 3), (14.06, 7.16, 14.07)))


if __name__ == '__main__':
    main()
