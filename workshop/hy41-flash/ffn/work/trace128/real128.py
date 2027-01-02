"""real128.py   made-up times on the lists of way 31, but the expert choices of trace64b (the same text, the same bits): two batches of 64 make one of 128. Writes engine_trace3/real128.txt. Also: tile counts must be those of the plan, counted here a second way, token by token."""
import subprocess, sys, collections
O = '/srv/dev-bulk/builds/hy41/ffn/'; W = '/srv/dev/projects/hy41-flash/ffn/work/'
subprocess.run([sys.executable, W + 'trace/synth.py', 'lists/rows128all.txt', O + 'engine_trace3/syn.txt', '128'], check=True)
E = {}
for l in open(O + 'engine_trace2/dump-trace64b/trace.txt'):
    if l[0] == 'E': q = l.split(); E[int(q[1]), int(q[2])] = q[3:]
with open(O + 'engine_trace3/real128.txt', 'w') as f:
    for l in open(O + 'engine_trace3/syn.txt'):
        if l[0] == 'E': q = l.split(); p, y = int(q[1]), int(q[2]); l = f'E {p} {y} ' + ' '.join(E[p, y] + E[p + 64, y]) + '\n'
        f.write(l)
sys.path.insert(0, W + 'trace'); import sheet
sheet.load(O + 'engine_trace3/real128.txt', 'lists/rows128all.txt'); tot = collections.Counter(); used = [0, 0]
assert {k for k in sheet.KEEP} == {(p, y) for p in (0, 128, 256, 1536, 1664, 1792) for y in range(19, 42) if y < 41 or p == 1792}, 'layers with kept halves'      # --lean: layer 41 has experts in the last batch only
for (p, y), v in sheet.E.items():
    if y == 41 and p != 1792: continue
    n = collections.defaultdict(lambda: [0, 0])
    for t in range(128):
        for e in v[t]: n[int(e)][t // 64] += 1
    want = [0] * 4
    for h in n.values():
        if y >= 19: b = sum(x % 8 for x in h if x % 8 in (1, 2)); a = sum(h) - b; r = a % 8; one = [a // 8 + (r > 4), 0 < r < 5, b // 2, b % 2]
        else: a = sum(h); r = a % 8; one = [a // 8 + (r > 4), r in (3, 4), r == 2, r == 1]
        want = [i + j for i, j in zip(want, one)]
    t, u, pairs = sheet.tiles(p, y); assert t == want and u == len(n) and sum(pairs) == 2048, (p, y, t, want); used[0] += u; used[1] += sum(len(set(E[q, y])) for q in (p, p + 64))
print('tiles of all batches and layers counted twice, equal; experts asked for in a batch of 128: %.0f, in its two of 64 together: %.0f' % (used[0] / 241, used[1] / 241))
