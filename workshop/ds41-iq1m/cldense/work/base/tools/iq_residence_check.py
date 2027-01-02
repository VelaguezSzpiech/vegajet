#!/usr/bin/env python3
"""Check paired residence sweep coverage and parity. Not a speed grade or a queue receipt."""
from collections import Counter
from itertools import product
import re
import sys

MASKS = (0x4000, 0, 0x10014000)
KINDS = ('window', 'expert', 'expert_set', 'shared_weight', 'selection')


def check(lines):
    seen = Counter()
    hashes = {}
    stats = set()
    for line in lines:
        if re.search(r'\b(FAIL|failed|QUARANTINE|STOPPED|FIRST_DIFF)\b', line):
            raise ValueError(line.strip())
        if line.startswith('prefill comparison PASS'):
            seen['end'] += 1
        if line.startswith('MEASURED stats_'):
            if not line.rstrip().endswith(' evicted_ms=0'):
                raise ValueError(line.strip())
            stats.add(line.split()[1])
        tag = next((t for t in ('PRECHECK EXACT', 'MEASURED EXACT', 'MEASURED ARM', 'RAW ARM',
                                'ARM LAUNCHES', 'NO_DIFF', 'COLD_REPLAY', 'CONTROL', 'LOGITS')
                    if line.startswith(t + ' ')), None)
        if not tag:
            continue
        d = dict(re.findall(r'(\w+)=(\S+)', line))
        p, m, a = key = tuple(int(d[k]) for k in ('pos', 'm', 'arm'))
        if key not in EXPECTED:
            raise ValueError(f'unexpected cell {key}')
        if tag.endswith('EXACT'):
            ok = line.rstrip().endswith(' PASS') and int(d['rows']) == m * 40
        elif tag == 'ARM LAUNCHES':
            n = int(d['checked'])
            ok = n > 0 and int(d['twins']) == (n if MASKS[a] else 0)
        elif tag == 'NO_DIFF':
            ok = d['base'] == '1'
            tag = line.split()[-1]
        elif tag == 'CONTROL':
            ok = d['none'] == d['first'] == d['replay'] == '1'
        elif tag == 'COLD_REPLAY':
            ok = d['equal'] == '1'
        elif tag == 'LOGITS':
            row = int(d['row'])
            h = d['step'], d['single']
            ok = all(re.fullmatch(r'[0-9a-f]{16}', x) for x in h) and hashes.setdefault((p, m, row), h) == h
            tag = row
        else:
            ok = int(d['opt'], 16) == MASKS[a]
            if tag == 'MEASURED ARM':
                ok &= d['reps'] == '20' and d['tokens_differ'] == '0'
                match = re.search(r'equal (\d+)/(\d+)', line)
                ok &= bool(match and match[1] == match[2] and int(match[1]) >= 4)
            else:
                values = line.split()[6:]
                ok &= len(values) == 20 and all(0 < float(x) < float('inf') for x in values)
        if not ok:
            raise ValueError(line.strip())
        seen[key, tag] += 1
    wanted = Counter({'end': 1})
    for key in EXPECTED:
        for tag in ('PRECHECK EXACT', 'MEASURED EXACT', 'MEASURED ARM', 'RAW ARM', 'ARM LAUNCHES',
                    'CONTROL', 'COLD_REPLAY', *KINDS, *range(key[1])):
            wanted[key, tag] += 2 if isinstance(tag, int) else 1
    if seen != wanted or len(stats) != 3:
        raise ValueError(f'coverage: missing={list((wanted-seen))[:3]} extra={list((seen-wanted))[:3]} stats={len(stats)}')


EXPECTED = set(product((16, 1200), (1, 6), range(len(MASKS))))
if __name__ == '__main__':
    try:
        with open(sys.argv[1]) as log:
            check(log)
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f'REJECT: {exc}')
    print('PASS residence masks, launch twins, exact checks, routing, logits and eviction counters')
