"""Validate complete target timeline coverage before publishing the shared paths."""
import collections
import json
from pathlib import Path
import sys

results = []
for name in sys.argv[1:]:
    steps = {}
    current = None
    for line in Path(name).read_text().splitlines():
        t = line.split('\t')
        if t[0] == 'M':
            key = int(t[1]), int(t[2])
            if t[3] == 'begin':
                assert key not in steps, ('duplicate', key)
                current = key
                steps[key] = dict(begin=int(t[4]), end=None, clocks=set(), packets=collections.Counter(), attention=collections.Counter())
            assert current == key
            if t[3] == 'end':
                steps[key]['end'] = int(t[4])
        elif t[0] in ('P', 'C'):
            assert current is not None and int(t[1]) == current[0]
            s = steps[current]
            if t[0] == 'C':
                s['clocks'].add(int(t[2]))
            else:
                s['packets'][int(t[2])] += 1
                if 'csa_rows' in t[4]:
                    s['attention'][int(t[2])] += 1
        else:
            raise ValueError(('record', t[0]))
    arms = sorted({s // 1000 for s, _ in steps})
    widths = collections.Counter(m for _, m in steps)
    for arm in arms:
        arm_widths = collections.Counter(m for s, m in steps if s // 1000 == arm)
        assert arm_widths == {2: 8, 3: 8, 4: 8, 5: 8}, (arm, arm_widths)
    for key, s in steps.items():
        assert s['end'] is not None and s['end'] > s['begin'], key
        assert s['clocks'] == {0, 1, 2}, key
        assert set(s['packets']) == {0, 1, 2}, key
        assert set(s['attention']) == {0, 1, 2}, (key, s['attention'])
    results.append(dict(file=name, verdict='PASS', steps=len(steps), arms=arms, widths=dict(widths),
                        total_packets=sum(sum(s['packets'].values()) for s in steps.values()),
                        csa_rows_launches_per_card=sorted({n for s in steps.values() for n in s['attention'].values()})))
print(json.dumps(results, indent=2))
