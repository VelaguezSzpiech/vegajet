#!/usr/bin/env python3
"""arms3.py POS [LOG]: one baseline and direct contrasts, one load per position.
A name pair shares an arm only when the two switches target disjoint row counts.
Only for the r8 direct contrasts, not the historical factorial design.
"""
import random
import re
import statistics as st
import sys

pos = int(sys.argv[1])
if pos not in (16, 1200):
    sys.exit('expected 16 or 1200')
# r7: never exercise the unfixed router1/routerrow. State has a separate sweep.
# IQ1_S and Q1_0 one-row paths switch independently of hybrid and m6z at M>1.
# IQ1_S is planar in every arm. File-only gu1s and hybrid cannot be tested here.
names = ['none', 'gu1q+m6z', 'head1', 'csanew', 'headpar', 'kavram', 'taskdirect']
if pos == 1200:
    # One long prompt plus cooling: only screen context-specific contrasts here.
    # PLANAR is fixed for this process; never label a file-layout GU bit a LUT win.
    names = ['none', 'csanew', 'csanew+rawsel', 'unioncache', 'idxfast', 'headpar']
if len(sys.argv) == 2:
    print(','.join(names))
    sys.exit()

raw, launches, equal, exact = {}, set(), {}, set()
passed = False
for line in open(sys.argv[2], errors='replace'):
    if line.startswith('prefill comparison PASS'):
        passed = True
    if re.search(r'\bFAIL\b|\bQUARANTINE\b', line):
        sys.exit('Rejected: ' + line.strip()[:240])
    x = re.match(r'MEASURED EXACT m=(\d+) pos=(\d+) .* PASS$', line)
    if x and int(x[2]) == pos:
        exact.add(int(x[1]))
    x = re.match(r'(RAW ARM|ARM LAUNCHES|MEASURED ARM) m=(\d+) pos=(\d+) arm=(\d+) (.*)', line)
    if not x or int(x[3]) != pos:
        continue
    key = m, a = int(x[2]), int(x[4])
    body = x[5]
    if x[1] == 'RAW ARM':
        if key in raw:
            sys.exit(f'Duplicate samples: {key}')
        raw[key] = [float(t) for t in body.split()[1:]]
    elif x[1] == 'ARM LAUNCHES':
        if re.search(r'checked=[1-9]\d*\b', body):
            launches.add(key)
    else:
        result = re.search(r'logits bit for bit against the first arm: equal (\d+)/(\d+) .*tokens_differ=(\d+) \[(.*)\]$', body)
        if not result or a >= len(names) or set(result[4].split('+')) != set(names[a].split('+')):
            sys.exit(f'Wrong arm or missing logits comparison: {key} {body}')
        equal[key] = result[1] == result[2] and int(result[2]) > 0 and result[3] == '0'

expected = {(m, a) for m in (1, 6) for a in range(len(names))}
# 41 sweep rounds; the first records the dispatch lists and is not in RAW ARM.
if not passed or exact != {1, 6} or not (expected == launches == raw.keys() == equal.keys()):
    sys.exit('Incomplete sweep, launch checks, parity or final status')
if any(len(v) != 40 or not all(0 < t < float('inf') for t in v) for v in raw.values()):
    sys.exit('Expected 40 positive timed samples after list recording')
rng = random.Random(1)
for m, a in sorted(expected):
    values = sorted(raw[m, a])
    base = names.index('csanew') if names[a] == 'csanew+rawsel' else 0
    delta = [1000 * (v - b) for v, b in zip(raw[m, a], raw[m, base])]
    ci = sorted(st.median(rng.choices(delta, k=len(delta))) for _ in range(4000))
    print(f'pos={pos} m={m} {names[a]:16} {values[20]:.3f} ms ({values[10]:.3f}-{values[30]:.3f}) '
          f'vs {names[base]} paired {st.median(delta):+.0f} us (95% {ci[100]:+.0f}..{ci[3899]:+.0f}) '
          f'{"equal" if equal[m, a] else "REJECT: logits differ"}')
if not all(equal.values()):
    sys.exit('Not all arms match')
