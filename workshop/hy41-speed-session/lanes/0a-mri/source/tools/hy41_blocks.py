#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Block table of one real-weight trace: time in the step, alone in a probe, read floor, difference.
   hy41_blocks.py TRACE STEP_US|at=LO [OUT.tsv]      STEP_US = unprofiled median of the same process; at=LO: the window of --profile-at that starts at LO
A stamp interval holds the stamp launch itself: cost = (sum of intervals - unprofiled step) / launches, DERIVED, taken off every block."""
import collections, re, sys
RATE, GAP = 862.0, 1.6          # GB/s of the read-only loop; us of an empty launch (MEASURED: kexp pack_1 'nop' 1.52 to 1.66, and the stamp itself)
Q8 = 17 / 16
FMT = {16: 66, 22: 82, 18: 98, 21: 110, 23: 136}
sparse = lambda l: l == 0 or l % 4 == 1
gate = lambda l: 16 if l <= 5 else 22 if l <= 15 else 18 if l <= 18 else 21 if l <= 29 else 23
up = lambda l: 18 if l == 15 else gate(l)
down = lambda l: 18 if l <= 7 else 21 if l <= 18 else 23
def heads(l, c): return (11, 11, 10)[c] if sparse(l) else (22, 21, 21)[c]
JOINED = {'q_a+kv_a+gate': (), 'attend+gate': ('attend', 'gate'), 'attend+gate+index_store': ('gate',), 'out+site_ffn': ('out', 'site_ffn'), 'ffn_out+site_attn': ('ffn_out', 'site_attn')}
def size(part, l, c):
    return sum(one(p, l, c) for p in JOINED.get(part, ())) or one(part, l, c)
def one(part, l, c):
    h = heads(l, c) if l >= 0 else 0
    v = h * 256
    return {'gate': v * 3072 * Q8, 'q_a+kv_a': 1600 * 3072 * Q8, 'q_a+kv_a+index_k': 1728 * 3072 * Q8, 'q_a+kv_a+gate': (1600 + v) * 3072 * Q8, 'q_a+kv_a+gate+index_k': (1728 + v) * 3072 * Q8, 'q_b': v * 1024 * Q8, 'k_b': h * 512 * 192 * Q8,
            'values': v * 512 * Q8, 'out': 3072 * v * Q8, 'ffn_in': 0 if SPLIT else 11.50e6, 'ffn_first': (168, 168, 176)[c] * 6144 + (520, 520, 496)[c] * 3264 + 3.34e6, 'ffn_out': 6.68e6,
            'expert_gate/up': 16 * 512 * 6 * (FMT[gate(l)] + FMT[up(l)]) if l > 0 else 0, 'expert_down': 16 * 1536 * 2 * FMT[down(l)] if l > 0 else 0,
            'engram_kv': 15360 * 1536 * Q8, 'dense_gate': 4608 * 3072 * Q8, 'dense_up': 4608 * 3072 * Q8, 'dense_down': 4608 * 3072 * Q8,
            'head': 40320 * 3072.0, 'attend': 512 * 1152 if not sparse(l) else 0,
            'site_ffn': 4 * 8 * 12288, 'site_attn': 4 * 8 * 12288, 'close': 4 * 8 * 12288}.get(part, 0)
# MEASURED alone, best proven kernel: q8 attn_c2_c3.log (kernels of the trace arm), ffn ffn4.log, kexp pair8.log (grid), dsexp pack2.log and pack3.log (units)
GU = {23: 23.25, 21: 28.26, 18: 27.7, 22: 27.9, 16: 27.1}
DOWN = {23: 14.59, 21: 15.93, 18: 15.7}
def probe(part, l, c):
    s = sparse(l)
    return {'q_a+kv_a+gate': 31.79, 'q_a+kv_a+gate+index_k': 20.23, 'q_b': 6.04 if s else 9.40, 'values': 6.02 if s else 9.90, 'out': 14.80 if s else 26.95,
            'expert_gate/up': GU[gate(l)] if l > 0 and l != 15 else None, 'expert_down': DOWN[down(l)] if l > 0 else None,
            'ffn_in': None if SPLIT else 28.75, 'ffn_out': 10.60, 'engram_kv': 34.55, 'site_ffn': 9.59, 'site_attn': 9.59}.get(part)
SPLIT = any(' part=ffn_first ' in x for x in open(sys.argv[1]))   # split_r2: the rows are read in ffn_first, ffn_in is only the choice
rows, n = {}, 0
AT = sys.argv[2][3:] if sys.argv[2].startswith('at=') else None
for s in open(sys.argv[1]):
    m = re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+)(?: at=(\d+))?', s)
    w = re.match(r'MRI window=(\d+):\d+ .* us=([\d.]+)', s)
    if w and w[1] == AT: bare = float(w[2])
    if m and m[6] == AT: rows[(int(m[1]), m[2], int(m[3]))] = float(m[4])
step = bare if AT else float(sys.argv[2])
per = [sum(v for k, v in rows.items() if k[2] == c) for c in range(3)]
num = [sum(1 for k in rows if k[2] == c) for c in range(3)]
stamp = (sum(per) / 3 - step) / (sum(num) / 3)
out, agg = [], collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0, 0.0])
for l, p in sorted({k[:2] for k in rows}):
    t = [rows.get((l, p, c), 0) - stamp for c in range(3)]
    c = max(range(3), key=lambda i: t[i])
    f, pr = max(size(p, l, i) for i in range(3)) / RATE / 1000, probe(p, l, c)
    out.append((l, p, c, t[c], pr, f, t[c] - f, (t[c] - pr) if pr else None, max(t) - min(t)))
    a = agg[p]; a[0] += 1; a[1] += t[c]; a[2] += pr or 0; a[3] += f; a[4] += (t[c] - pr) if pr else 0; a[5] += max(t) - min(t)
sparse_n = sum(1 for k in rows if k[2] == 0 and k[0] == 9); window_n = sum(1 for k in rows if k[2] == 0 and k[0] == 14)
print(f'launches in layer 9 (sparse) {sparse_n}, layer 14 (window) {window_n}, all layers {sum(num) / 3 / 42:.1f} on average')
print(f'launches per card {num}  intervals {[round(x) for x in per]}  unprofiled {step:.0f}  one stamp {stamp:.2f} us')
print(f'{"block":24s} {"n":>3s} {"step":>8s} {"probe":>8s} {"floor":>7s} {"-floor":>8s} {"-probe":>8s} {"launch":>7s} {"rest":>8s} {"skew":>6s}')
T = [0] * 6
for p, a in sorted(agg.items(), key=lambda x: x[1][3] - x[1][1]):
    g = GAP * a[0]
    print(f'{p:24s} {a[0]:3d} {a[1]:8.0f} {a[2] or float("nan"):8.0f} {a[3]:7.0f} {a[1]-a[3]:8.0f} {a[4] if a[2] else float("nan"):8.0f} {g:7.0f} {a[1]-a[3]-g:8.0f} {a[5]:6.0f}')
    for i, x in enumerate(a): T[i] += x
print(f'{"sum":24s} {T[0]:3d} {T[1]:8.0f} {T[2]:8.0f} {T[3]:7.0f} {T[1]-T[3]:8.0f} {T[4]:8.0f} {GAP*T[0]:7.0f} {T[1]-T[3]-GAP*T[0]:8.0f} {T[5]:6.0f}')
if len(sys.argv) > 3:
    with open(sys.argv[3], 'w') as f:
        f.write('layer\tblock\tslowest_card\tstep_us\tprobe_us\tfloor_us\tminus_floor\tminus_probe\tskew_us\n')
        for r in out: f.write('\t'.join('' if x is None else f'{x:.2f}' if isinstance(x, float) else str(x) for x in r) + '\n')
