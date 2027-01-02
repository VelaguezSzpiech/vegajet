#!/usr/bin/env python3
"""agg_bench.py -- folds N runs of `bench_two_region --bench` into one report table.

The box is shared, so a single run drifts (w9 measured up to 30% between identical configs).  Every
number below is the median of the per-run medians, and the per-run medians are printed too so the
spread is visible instead of hidden.
"""
import re
import sys


def rows(path):
    out = []
    for line in open(path):
        if not line.startswith('|'):
            continue
        f = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(f) != 14 or not re.match(r'^\d+$', f[0]):
            continue
        out.append({
            'M': int(f[0]), 'cache': f[1], 'chunks': int(f[2]), 'layout': f[3],
            'mean': float(f[4]), 'med': float(f[5]), 'p90': float(f[6]), 'p99': float(f[7]),
            'reads': float(f[8]), 'payload': float(f[9]), 'scale': float(f[10]),
            'kb': float(f[11]), 'rps': float(f[12]),
        })
    return out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def main(paths):
    runs = [rows(p) for p in paths]
    keys, seen = [], set()
    for r in runs:
        for row in r:
            k = (row['M'], row['cache'], row['layout'])
            if k not in seen:
                seen.add(k)
                keys.append(k)
    by = {}
    for r in runs:
        for row in r:
            by.setdefault((row['M'], row['cache'], row['layout']), []).append(row)

    print('| M | cache | layout | median ms per run | median ms (of runs) | p90 ms | io reads/chunk | payload | scale | KiB/chunk | rows/s |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    med = {}
    for k in keys:
        rs = by[k]
        m = median([x['med'] for x in rs])
        med[k] = m
        per = ' / '.join('%.2f' % x['med'] for x in rs)
        print('| %d | %s | %s | %s | **%.2f** | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f |' % (
            k[0], k[1], k[2], per, m, median([x['p90'] for x in rs]),
            median([x['reads'] for x in rs]), median([x['payload'] for x in rs]),
            median([x['scale'] for x in rs]), median([x['kb'] for x in rs]),
            median([x['rps'] for x in rs])))

    print('\n### delta of two-region vs interleaved (median of the per-run medians)\n')
    print('| M | cache | interleaved ms | two-region ms | delta ms | delta % | extra io reads/chunk | extra KiB/chunk |')
    print('|---|---|---|---|---|---|---|---|')
    for k in keys:
        if k[2] != 'two-region':
            continue
        ki = (k[0], k[1], 'interleaved')
        if ki not in med:
            continue
        ti = [x for x in by[k] if True]
        ii = by[ki]
        di = med[k] - med[ki]
        reads = median([x['reads'] for x in ti]) - median([x['reads'] for x in ii])
        kb = median([x['kb'] for x in ti]) - median([x['kb'] for x in ii])
        print('| %d | %s | %.2f | %.2f | %+.2f | %+.1f%% | %+.0f | %+.0f |' % (
            k[0], k[1], med[ki], med[k], di, 100.0 * di / med[ki] if med[ki] else 0.0, reads, kb))

    # scale-granule section and repack cost, from the first run
    txt = open(paths[0]).read()
    m = re.search(r'### Scale-region granule.*?\n\n(.*?)\n\n', txt, re.S)
    if m:
        print('\n### scale-region granule (from %s)\n' % paths[0])
        print(m.group(1))
    m = re.search(r'sequential write.*?Two-region mode does neither\.\n', txt, re.S)
    if m:
        print('\n### repack cost (from %s)\n' % paths[0])
        print(m.group(0))


if __name__ == '__main__':
    main(sys.argv[1:])
