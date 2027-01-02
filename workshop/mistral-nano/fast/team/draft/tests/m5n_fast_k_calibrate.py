# SPDX-License-Identifier: AGPL-3.0-only
"""Regenerate Fast margin priors, validating their alignment with raw MTP replay."""
import bisect
import json
from pathlib import Path
import sys


def observations(root):
    traces = [json.loads(s) for s in (root / 'public-mtp.jsonl').read_text().splitlines()]
    assert len(traces) == 9
    for trace in traces:
        path = (root / 'bench' / trace['trace']).with_suffix('.mtp')
        rows = [list(map(float, s.split())) for s in path.read_text().splitlines()]
        assert len(rows) == len(trace['accepted']) == len(trace['margin']) == 255
        for i, row in enumerate(rows):
            margin = row[3:-1:3]
            assert len(margin) == 7 and margin == trace['margin'][i]
            accepted = 0
            for tok, target in zip(row[2:-1:3], rows[i:]):
                if tok != target[-1]:
                    break
                accepted += 1
            assert accepted == trace['accepted'][i]
            yield i, accepted, margin


def fit(root):
    data = list(observations(root))
    # Anchor d0 prior from calibration2.log. Shrink each subsequent depth
    # toward the previous fitted curve; pool adjacent inversions by mass.
    prev = [.31, .37, .47, .52, .60, .76, .86, .96, .99]
    edges = [.5, 1, 1.5, 2, 3, 4, 6, 10]
    for d in range(7):
        samples = [(a > d, bisect.bisect_right(edges, m[d]), m[d-1])
                   for i, a, m in data if a >= d and i+d < 255]
        blocks = []
        for j, p in enumerate(prev):
            hits = [x for x, k, _ in samples if k == j]
            blocks.append((sum(hits)+16*p, len(hits)+16, 1))
            while len(blocks) > 1:
                x, y = blocks[-2:]
                if x[0]/x[1] <= y[0]/y[1]:
                    break
                blocks[-2:] = [tuple(a+b for a, b in zip(x, y))]
        prev = [min(.995, x/n) for x, n, count in blocks for _ in range(count)]
        print(d, len(samples), 'mean=%.3f' % (sum(x for x, _, _ in samples)/len(samples)),
              ','.join('%.3f' % p for p in prev))
        if d:
            for name, group in [('low', [x for x, _, f in samples if f < 2]),
                                ('high', [x for x, _, f in samples if f >= 6])]:
                print(name, '%.3f' % (sum(group)/len(group)))


if __name__ == '__main__':
    fit(Path(sys.argv[1]))
