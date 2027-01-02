"""site_split.py LOG [ENTRY]  Exchange sites of a k-row pass from the stamps: a card's time above the shortest of the three cards at the same site = waiting for a slower card."""
import re, sys, collections, statistics as st
rows = collections.defaultdict(list)
for l in open(sys.argv[1], errors='replace'):
    m = re.match(r'MRI layer=(\S+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+) rows=(\d) entry=(\d+)', l)
    if m: rows[m[6], m[7]].append((m[2], int(m[1]), int(m[3]), float(m[4])))
for (k, e), R in sorted(rows.items()):
    out = []
    for part in ('site_ffn', 'site_attn'):
        T = collections.defaultdict(lambda: [[], [], []])
        for p, l, c, u in R:
            if p == part: T[l][c].append(u)
        n = min(len(x) for v in T.values() for x in v); wait = [0.]*3; base = []; tot = [0.]*3
        for v in T.values():
            for i in range(n):
                q = [v[c][i] for c in range(3)]; b = min(q); base.append(b)
                for c in range(3): wait[c] += (q[c]-b)/n; tot[c] += q[c]/n
        out.append(f'{part}: {len(T)} sites x {n} passes, sum per card {[round(x) for x in tot]}, of it waiting {[round(x) for x in wait]}, shortest card per site: median {st.median(base):.1f} min {min(base):.1f} sum {sum(base)/n:.0f} us')
    print(f'k={k} entry {e} |', '\n             '.join(out))
