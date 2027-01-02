"""synth.py LISTS OUT [ROWS]   made-up trace with known clocks (card 1 +5000, card 2 -7000 us), launch times, stamps (2 us a launch) and waits, to test sheet.py"""
import sys, random
random.seed(5); D = {}; N = int(sys.argv[3]) if len(sys.argv) > 3 else 64
for l in open(sys.argv[1]):
    if l[0] == 'D': q = l.rstrip('\n').split(' ', 9); D.setdefault((int(q[1]), int(q[2])), []).append((int(q[4]), q[9].rsplit(' ', 1)[0]))
f = open(sys.argv[2], 'w'); off = (1e6, 1e6 + 5000, 1e6 - 7000); true = [0.] * 3; tru_work = {}
for p in sorted({k[0] for k in D}):
    for l in range(1, 42): f.write(f'E {p} {l} ' + ' '.join(str(x) for _ in range(N) for x in random.sample(range(512), 16)) + '\n')
    t = [100. * 3] * 3; t = [100.] * 3; i = 0; X = [D[p, c] for c in range(3)]; seg = 0; out = [[], [], []]; plain = 0
    while i < len(X[0]):
        k = X[0][i][1]
        if 'relay_tx' in k:
            last = max(t); 
            for c in range(3): true[c] += last - t[c]
            for c in range(3): e1 = last + 60 * N / 64; e2 = last + 124 * N / 64 + random.random() * 4; out[c] += [(seg, i, X[c][i], t[c], e1), (seg, i + 1, X[c][i + 1], e1, e2)]; t[c] = e2
            i += 2
            if i // 450 > seg: seg += 1; t = [max(t) + 30] * 3
            continue
        for c in range(3): d = 8 + 2 + (7 * random.random()); out[c].append((seg, i, X[c][i], t[c], t[c] + d)); t[c] += d
        i += 1
    n = len(X[0]); full = max(t); f.write(f'B 0 {p} 0 {full - 2 * n:.1f}\nB 1 {p} 1 {full:.1f}\nB 2 {p} 0 {full - 2 * n:.1f}\n')
    for c in range(3):
        for s, li, (ly, nm), a, b in out[c]: f.write(f'L {p} {c} {s} {li} {ly} {round((a + off[c]) * 25)} {round((b + off[c]) * 25)} {nm}\n')
w = len({k[0] for k in D}) * N; print('true waiting us a token a card', [round(x / w, 2) for x in true])
