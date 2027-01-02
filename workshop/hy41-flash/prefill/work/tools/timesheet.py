#!/usr/bin/env python3
"""Time sheet per token at 128 and 256 rows and the ladder of structural steps. Times at 128 rows: MEASURED on card 0 (v7-128-c0) x layers, experts by REAL
task counts. 256 rows: DERIVED on the line through 64 and 128. Floors: multiply-adds at the FP32 peak (pre3 account). Uses pq2's timeline model."""
import io, contextlib, sys
sys.argv = sys.argv[:1]; ns = {}
with contextlib.redirect_stdout(io.StringIO()): exec(open('/srv/dev/projects/hy41-flash/pq2/work/tools/timeline.py').read(), ns)
SITE, WIN, SP, F, TASK, UP, DN, line, experts, DENSE, run = (ns[k] for k in 'SITE WIN SP F TASK UP DN line experts DENSE run'.split())
GRP = {'gate + q_a': ('qa', 'gate'), 'kv_a': ('kv',), 'q_b, k_b, v_b': ('q_b', 'k_b', 'v_b'), 'out': ('out',), 'values': ('values',), 'score': ('score',), 'query, turn, gate mul': ('query', 'turn', 'gmul')}
FG = {'router product (F32)': ('router',), 'routed down/up, shared': ('rd', 'shgu', 'shd', 'ru'), 'top16, plan, gather, act, combine': ('top', 'act', 'plan', 'gather', 'eact', 'comb')}
# floors, us a token, whole matrices on every card: million multiply-adds / 6624 per us
FL = {'q_b, k_b, v_b': 58.8, 'out': 94.0, 'values': 27.7, 'score': 27.7, 'experts': 233.7, 'router product (F32)': 9.7, 'routed down/up, shared': 87.6}
D = 3072
FL['gate + q_a'] = (622.9 + 42 * 1024 * D / 1e6) / 6.624; FL['kv_a'] = 42 * 576 * D / 1e6 / 6.624
rows = []
for n in (128, 256):
    t = {}
    for g, ks in GRP.items(): t[g] = sum(30 * line(WIN[k], n) + 12 * line(SP[k], n) for k in ks) / n
    t['sites'] = 84 * sum(line(p, n) for p in SITE.values()) / n
    for g, ks in FG.items(): t[g] = 41 * sum(line(F[k], n) for k in ks) / n
    t['experts'] = 41 * experts(n) / n; t['exchange x8'] = 397.0; t['Engram (ESTIMATE)'] = 35.0; rows.append(t)
print(f"{'part, us a token, busiest card':36s}{'128':>8s}{'256':>8s}{'floor':>8s}{'gap 128':>9s}{'gap 256':>9s}")
for k in sorted(rows[0], key=lambda k: -rows[0][k]):
    f = FL.get(k, 0 if 'exch' not in k else 199); print(f"{k:36s}{rows[0][k]:8.0f}{rows[1][k]:8.0f}{f:8.0f}{rows[0][k]-f:9.0f}{rows[1][k]-f:9.0f}")
s = [sum(r.values()) for r in rows]; print(f"{'sum':36s}{s[0]:8.0f}{s[1]:8.0f}   = {1e6/s[0]:.0f} and {1e6/s[1]:.0f} tok/s")
# experts with tiles of 16: cost per multiply-add = 1 + 7 / T slots (decoding 7 slots a weight, pq2). us of a task = K * T * (1 + 7 / T) fitted at T = 8 MEASURED.
S16 = {256: (.740, .153, .066, .025, .016), 128: (.603, .197, .112, .051, .036), 512: (.870, .086, .030, .010, .005)}
def exp16(n):
    a8 = UP[0] + DN[0]; per = {16: a8 * (16 + 7) / (8 + 7) / 16, 8: a8 / 8, 4: (UP[1] + DN[1]) / 4, 2: (UP[2] + DN[2]) / 2, 1: UP[3] + DN[3]}
    return 41 * 16 * sum(x * per[T] for x, T in zip(S16[n], (16, 8, 4, 2, 1)))
base = lambda **k: {**dict(own=0, dense=1, router=1, core=1, exp=1, pack=4 / 3), **k}
print('\nLADDER, each line on top of the one before (event model of pq2, exchange waits included), DERIVED unless said')
last = None
def step(name, N, h, d):
    global last
    u, idle, lk = run(N, h, d); print(f"{name:88s}{N:4d} x {h}{u:7.0f} us{1e6/u:6.0f} tok/s{'' if last is None else f'{last-u:7.0f} saved'}"); last = u
step('today, whole matrices', 128, 1, base())
step('1 split by rows, exchange in 64-byte lines (built, --split)', 128, 1, base(own=1, pack=16/15))
step('2 256 rows in a batch', 256, 1, base(own=1, pack=16/15))
g = {n: 41 * experts(n) / n / exp16(n) for n in (128, 256, 512)}
step(f'3 expert tiles of 16 tokens (x{g[256]:.2f} on experts)', 256, 1, base(own=1, pack=16/15, exp=g[256]))
step('4 dense products as even streams, 1.25x (ESTIMATE; pq simulated 1.13 to 1.5)', 256, 1, base(own=1, pack=16/15, exp=g[256], dense=1.25))
step('5 values and score 1.4x, router read once per batch 2x (ESTIMATE)', 256, 1, base(own=1, pack=16/15, exp=g[256], dense=1.25, core=1.4, router=2))
step('6 512 rows', 512, 1, base(own=1, pack=16/15, exp=g[512], dense=1.25, core=1.4, router=2))
step('7 two batches out of step, exchange by the copy engine beside the products (UNPROVEN)', 256, 2, base(own=1, pack=16/15, exp=g[256], dense=1.25, core=1.4, router=2))
print('\nWITH 8-BIT PRODUCTS (accuracy rule in force today refutes them), on top of line 6 / 7')
for nm, de, ex in (('two planes, 1.46x simulated on DeepSeek', 1.25 * 1.46, 1.3), ('one plane, 2.6x MEASURED on DeepSeek dense; experts 1.8x ESTIMATE', 1.25 * 2.1, 1.8)):
    for N, h in ((512, 1), (256, 2)):
        u, i, l = run(N, h, base(own=1, pack=16/15, exp=g[N] * ex, dense=de, core=1.4, router=2)); print(f"  {nm:80s}{N:4d} x {h}{u:7.0f} us{1e6/u:6.0f} tok/s")
u, i, l = run(512, 2, base(own=1, pack=16/15, exp=g[512], dense=1.25, core=1.4, router=2)); print(f"\nFP32, everything above, 512 x 2: {u:.0f} us = {1e6/u:.0f} tok/s")
u, i, l = run(512, 2, base(own=1, pack=16/15, exp=g[512] * 1.8, dense=1.25 * 2.1, core=1.4, router=2)); print(f"8-bit one plane, 512 x 2: {u:.0f} us = {1e6/u:.0f} tok/s, queue idle {100*i:.0f} %, link {l:.0f} us")
# strongest exact case: dense at 85 % of the FP32 peak
u, i, l = run(512, 2, base(own=1, pack=16/15, exp=g[512], dense=1.9, core=2.0, router=3)); print(f"FP32, dense products near 85 % of the peak, core 2x: 512 x 2: {u:.0f} us = {1e6/u:.0f} tok/s")
