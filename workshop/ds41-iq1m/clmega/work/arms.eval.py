#!/usr/bin/env python3
"""arms.eval.py LOG: medians, paired difference to arm 0 and to the arm before (95 % bootstrap interval), bits and checks per arm."""
import random, re, statistics as st, sys
raw, info, pre, post, ctl, cold = {}, {}, set(), set(), {}, {}
T = open(sys.argv[1], errors='replace').read()
for l in T.splitlines():
    m = re.match(r'RAW ARM m=(\d+) pos=(\d+) arm=(\d+) opt=\S+((?: [\d.]+)+)', l)
    if m: raw.setdefault((int(m[2]), int(m[1])), {})[int(m[3])] = [float(v) for v in m[4].split()]
    m = re.match(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*equal (\d+)/(\d+) relL2=(\S+) tokens_differ=(\d+)', l)
    if m: info[int(m[2]), int(m[1]), int(m[3])] = f'bitEq {m[4]}/{m[5]} relL2 {m[6]} tokens_differ {m[7]}'
    m = re.match(r'(PRECHECK|MEASURED) EXACT m=(\d+) pos=(\d+) .* arm=(\d+) (PASS|FAIL)$', l)
    if m and m[5] == 'PASS': (pre if m[1] == 'PRECHECK' else post).add((int(m[3]), int(m[2]), int(m[4])))
    m = re.match(r'COLD_REPLAY m=(\d+) pos=(\d+) arm=(\d+) equal=(\d+)', l)
    if m: cold[int(m[2]), int(m[1]), int(m[3])] = int(m[4])
random.seed(1)
def diff(a, b):
    d = [1000*(x-y) for x, y in zip(a, b)]; s = sorted(st.median(random.choices(d, k=len(d))) for _ in range(4000))
    return f'{st.median(d):+.0f} [{s[100]:+.0f},{s[3899]:+.0f}]'
for (p, m), a in sorted(raw.items()):
    print(f'position {p}, {m} rows')
    for i, t in sorted(a.items()):
        v = sorted(t); k = p, m, i
        print(f'  arm {i} n={len(t)} {st.median(t):.3f} ms [{v[len(v)//4]:.3f},{v[3*len(v)//4]:.3f}] vs 0: {diff(t, a[0]) if i else "-"} us, vs before: {diff(t, a[i-1]) if i else "-"} us | {info[k]} | exact before/after {k in pre}/{k in post} replay {cold.get(k)}')
print('final', 'PASS' if 'prefill comparison PASS' in T else 'NOT PASSED', '| FAIL lines', len(re.findall(r'\bFAIL\b|QUARANTINE', T)), '|', *re.findall(r'(peak memory.*)', T)[-1:])
