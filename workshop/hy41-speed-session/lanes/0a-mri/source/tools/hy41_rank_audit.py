#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Reconcile a single stamped MRI case with an explicitly paired unstamped card time.

The engine profiles only the final entry. Never infer the matched baseline from
another arm's adjacent MEASURED line. Residual includes baseline/load noise.
"""
import argparse
import math
import re
from collections import Counter, defaultdict
from statistics import mean

ROW = re.compile(r'^MRI layer=(-?\d+) part=(.*?) card=(\d+) us=(\S+) launches=(\d+)(?: at=(\d+))?\s*$')


def reconcile(lines, card_us, position=None):
    if not math.isfinite(card_us) or card_us <= 0:
        raise ValueError('expected positive unstamped card time')
    seen = defaultdict(dict)
    for line in lines:
        if not line.startswith('MRI layer='):
            continue
        match = ROW.fullmatch(line)
        if not match:
            raise ValueError('bad MRI row: ' + line.strip())
        layer, part, card, us, launches, at = match.groups()
        if at != position:
            continue
        row = seen[layer, part]
        if card in row:
            raise ValueError(f'duplicate rank for {layer}/{part}: select one case')
        if not math.isfinite(float(us)) or float(us) < 0 or int(launches) < 1:
            raise ValueError('invalid duration or launch count')
        row[card] = float(us), int(launches)
    if not seen:
        raise ValueError('no matching MRI data')
    sums = [Counter() for _ in range(3)]
    count = Counter()
    upper = 0.0
    for (layer, part), row in seen.items():
        if set(row) != {'0', '1', '2'} or len({n for _, n in row.values()}) != 1:
            raise ValueError(f'incomplete or inconsistent ranks at {layer}/{part}')
        count[part] += row['0'][1]
        upper += max(us for us, _ in row.values())
        for rank, (us, _) in row.items():
            sums[int(rank)][part] += us
    totals = [sum(rank.values()) for rank in sums]
    residual = (mean(totals) - card_us) / sum(count.values())
    net = {part: mean(rank[part] for rank in sums) - residual * n for part, n in count.items()}
    return totals, upper, residual, net


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace')
    parser.add_argument('card_us', type=float, help='matched unstamped on-card µs, not token-to-token')
    parser.add_argument('--at', help='position for a ranged profile')
    args = parser.parse_args()
    with open(args.trace, errors='replace') as stream:
        totals, upper, residual, net = reconcile(stream, args.card_us, args.at)
    print('DERIVED stamped rank totals (us):', *(f'{t:.2f}' for t in totals))
    print(f'DERIVED sum of maxima {upper:.2f}, excess vs mean {upper-mean(totals):.2f}, residual/launch {residual:.3f}')
    for part in sorted(net, key=net.get, reverse=True):
        print(f'DERIVED {part:30} {net[part]:8.2f}')
    print(f'DERIVED total {sum(net.values()):.2f}')
