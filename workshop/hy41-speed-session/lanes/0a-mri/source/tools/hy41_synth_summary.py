#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Read one-load synthetic A/B logs. Group compact attention with all attention,
not unclassified time. A timing with missing data or mismatches is not a win.
"""
import collections
import re
import sys


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(lines):
    ranges = {}
    for line in lines:
        if line.startswith('PASS ') and 'dispatches checked before activation' in line:
            require(not any(ranges.values()), 'preflight after measured data')
            ranges.clear()  # prior RANGE lines only describe planned work
        elif line.startswith('== RANGE '):
            start, steps = map(int, re.match(r'== RANGE from=(\d+) steps=(\d+)', line).groups())
            require(start not in ranges and steps > 1, 'duplicate or empty range')
            ranges[start] = arms = {}
        elif line.startswith('MEASURED arm='):
            name, t, n, layers = re.match(r'MEASURED arm=(\S+).*?: (\d+) us .*; (\d+) steps, (\d+) layers', line).groups()
            require(name not in arms and int(layers) == 42 and 0 < int(n) < steps and int(t), 'bad arm or length')
            arms[name] = dict(t=int(t), exact=True if not arms else None, stamps=collections.Counter(), layers=[set() for _ in range(3)])
        elif line.startswith('EQUAL arm='):
            name, bad, n, worst, other = re.match(r'EQUAL arm=(\S+): (\d+) of (\d+) steps over relL2 \S+, worst (\S+), (\d+) other', line).groups()
            require(int(n) == steps, 'incomplete comparison')
            bits = re.search(r'(\d+) bitwise logit differences',line)
            arms[name]['bits'] = int(bits[1]) if bits else None
            arms[name]['exact'] = int(bad) == int(other) == 0 and float(worst) == 0 and not arms[name]['bits']
        elif line.startswith('LEVEL arm='):
            x = dict(w.split('=') for w in line.split()[1:])
            a = arms[x['arm']]
            c, layer = int(x['card']), int(x['layer'])
            a['layers'][c].add(layer)
            a['stamps'][c, x['part']] += float(x['us'])
    require(set(ranges) == {0, 1000}, 'need short and long ranges')
    return ranges


def report(ranges):
    good = True
    for start, arms in ranges.items():
        require(list(arms) == list(ranges[0]) and len(arms) > 1, 'different arms across ranges')
        base = next(iter(arms.values()))['t']
        for name, a in arms.items():
            require(a['exact'] is not None, 'missing comparison for ' + name)
            require(all(set(range(42)) <= a['layers'][r] and (r, 'head') in a['stamps'] for r in range(3)), 'missing layers or ranks')
            good &= a['exact']
            t = a['t']
            totals = collections.Counter()
            for (rank, part), duration in a['stamps'].items():
                if 'attend' in part or part in ('q_a+kv_a+gate+index_k', 'q_a+kv_a+gate', 'q_a+kv_a', 'query_norm', 'index_k', 'index_store', 'q_b', 'k_b', 'values', 'out'):
                    group = 'attention'
                elif part.startswith('expert_'):
                    group = 'experts'
                elif part.startswith('site_') or part == 'close':
                    group = 'sites'
                elif part in ('ffn_in', 'ffn_out', 'head'):
                    group = part
                elif part.startswith(('engram', 'dense_')) or part == 'act':
                    group = 'engram+dense'
                else:
                    group = part
                totals[rank, group] += duration
            rank = max(range(3), key=lambda r: sum(v for (c, _), v in totals.items() if r == c))
            parts = ' '.join(f'{k}={v:.1f}' for (r, k), v in totals.items() if r == rank)
            equality = 'bit-exact logits and tokens' if a.get('bits') == 0 else 'zero logit relL2 and same tokens'
            if name == next(iter(arms)): equality = 'control'
            print(f'{start} {name} {t} us {1e6/t:.1f} tok/s {1e8/t/261:.1f}% ceiling delta={t-base:+} us',
                  equality if a['exact'] else 'NOT EXACT', f'stamps rank={rank}', parts)
    return good


if __name__ == '__main__':
    with open(sys.argv[1]) as log:
        sys.exit(0 if report(read(log)) else 3)
