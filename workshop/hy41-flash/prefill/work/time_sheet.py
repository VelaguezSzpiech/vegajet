#!/usr/bin/env python3
"""time_sheet.py LOG [LOG...]   MEASURED time sheet of a prefill speed run from its MRI lines: us a token per launch kind and way, busiest card, and
"expert up/down" per weight format (the check for tiles of 16: does an IQ3_S layer really take about 1.7 times as long as an IQ4_XS layer?).
Per part and layer the largest of the three cards counts; the stamps stand between the launches, so waiting inside a launch is part of it."""
import collections, re, statistics as st, struct, sys
G = '/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
NAME = {16: 'IQ2_XXS', 18: 'IQ3_XXS', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS'}

def formats():
    f = open(G, 'rb'); rd = lambda s: struct.unpack('<' + s, f.read(struct.calcsize('<' + s))); text = lambda: f.read(rd('Q')[0]).decode('utf8', 'replace')
    Z = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; _, _, nt, nk = rd('4sIQQ'); out = {}
    for _ in range(nk):
        text(); t = rd('I')[0]
        if t == 8: text()
        elif t == 9:
            e, n = rd('IQ')
            if e == 8: [f.seek(rd('Q')[0], 1) for _ in range(n)]
            else: f.seek(Z[e] * n, 1)
        else: f.read(Z[t])
    for _ in range(nt):
        n = text(); d = rd('I')[0]; rd(f'{d}Q'); t, _ = rd('IQ')
        m = re.match(r'blk\.(\d+)\.ffn_(gate|up|down)_exps', n)
        if m: out[int(m[1]), m[2]] = NAME.get(t, str(t))
    return out

fmt = formats()
for log in sys.argv[1:]:
    text = open(log, errors='replace').read(); m = re.search(r'MEASURED prefill \S+ batch=(\d+)', text)
    if not m: print(log, ': no speed pass in it'); continue
    N = int(m[1]); T = collections.defaultdict(dict); L = collections.defaultdict(int)
    for w, l, p, c, us, n in re.findall(r'MRI way=(\S+) layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+)', text): T[w, p, int(l)][int(c)] = float(us); L[w, p] += int(n) if c == '0' else 0
    ways = sorted({k[0] for k in T}); print(f'{log}: {N} rows, us a token (MEASURED, one stamped pass)')
    for w, us, tok in re.findall(r'MEASURED prefill (\S+) batch=\d+ \S+ gpu median ([\d.]+) us \(([\d.]+) tok/s', text): print(f'  {w}: median without stamps {float(us) / N:.1f} us a token, {tok} tok/s')
    parts = collections.defaultdict(lambda: collections.defaultdict(float))
    for (w, p, l), v in T.items(): parts[p][w] += max(v.values()) / N
    print('  %-34s' % 'launch kind' + ''.join('%10s %5s' % (w, 'n') for w in ways))
    for p, v in sorted(parts.items(), key=lambda x: -max(x[1].values())): print('  %-34s' % p + ''.join('%10.1f %5d' % (v.get(w, 0), L[w, p]) for w in ways))
    print('  %-34s' % 'sum' + ''.join('%10.1f %5d' % (sum(v.get(w, 0) for v in parts.values()), sum(L[w, p] for p in parts)) for w in ways))
    for w in ways:
        for p, which in (('expert_up', ('gate', 'up')), ('expert_down', ('down',))):
            by = collections.defaultdict(list)
            for (a, q, l), v in T.items():
                if a == w and q == p and l > 0: by['/'.join(sorted({fmt[l, k] for k in which}))].append(max(v.values()) / N)
            ref = st.median(by['IQ4_XS']) if by.get('IQ4_XS') else None
            for f, x in sorted(by.items()): print(f'  {w} {p} {f}: {len(x)} layers, median {st.median(x):.2f} us a token per layer' + (f', {st.median(x) / ref:.2f} x IQ4_XS' if ref else ''))
