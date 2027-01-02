#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_site_log.py DIR [LO:HI]   Takes the mixing sites apart from the clocks of vj_hy41_site4_log (arm form @sitelog, DIR/sites.log, DIR/sites.names).
The parts of one site on one card follow the group that sends its sums last and add up to the time between the two stamps around the launch:
launch   stamp before -> first group begins (stamped steps only)      spread   first group begins -> this group begins
own      begins -> its cells sent, its streams and weights read, folded (loads)    meet1    until it starts to wait
late     a peer had not yet sent this group's cells (two clocks)      link     sent (or this group waiting) -> cells seen by both waves
sums     cells seen -> group sums sent                                groups   -> sums of all eight groups here (last group)
finish   -> last store confirmed                                      end      -> stamp behind the launch (stamped steps only)
Clock offsets: per step, from the fastest exchange in both directions, so a constant difference between two directions stays hidden in link and late."""
import sys, numpy as np
C, S, G, W = 3, 96, 8, 16
d = sys.argv[1]; lo, hi = map(int, sys.argv[2].split(':')) if len(sys.argv) > 2 else (1, 1 << 30)
raw = open(d+'/sites.log', 'rb').read(); names = [l.rstrip('\n').split('\t') for l in open(d+'/sites.names')]; at = 0; steps = {}
while at < len(raw):
    e, pos, c, n = np.frombuffer(raw, '<u4', 4, at); at += 16
    log = np.frombuffer(raw, '<u8', S*G*W, at).reshape(S, G, W).astype(np.int64); at += S*G*W*8
    st = np.frombuffer(raw, '<u8', n, at).astype(np.int64); at += int(n)*8
    if lo <= pos < hi: steps.setdefault((int(e), int(pos)), {})[int(c)] = (log, st)
P = ('launch', 'spread', 'own', 'meet1', 'late', 'link', 'sums', 'groups', 'finish', 'end')
rows = {k: [] for k in ('stamped', 'plain')}; extra = {}; lat = {}
sites = [i for i, (n, _) in enumerate(names) if n in ('site attn', 'site ffn')]
for (e, pos), card in steps.items():
    if len(card) != 3: continue
    L = np.stack([card[c][0] for c in range(3)])/25.0                       # card, site, group, word
    N = int((L[0, :, 0, 0] > 0).sum()); L = L[:, :N]
    peers = [[p for p in range(3) if p != c] for c in range(3)]
    seen = np.full((3, 3, N, G), np.nan)
    for c in range(3):
        for j, p in enumerate(peers[c]): seen[c, p] = np.maximum(L[c, :, :, 6+j], L[c, :, :, 8+j])
    fast = lambda c, p: np.nanmin(seen[c, p]-L[p, :, :, 1])
    off = [0.0]+[(fast(c, 0)-fast(0, c))/2 for c in (1, 2)]                 # clock of card c minus clock of card 0
    st = [card[c][1]/25.0 for c in range(3)]; kind = 'stamped' if len(st[0]) else 'plain'
    use = [i for i in sites if i+1 < len(st[0])] if len(st[0]) else []
    if len(use) != N:                                                      # start-only sites have no log: match by time
        use = [next(i for i in range(len(st[0])-1) if st[0][i] <= L[0, s, :, 0].min() < st[0][i+1]) for s in range(N)] if len(st[0]) else []
    for c in range(3):
        for s in range(N):
            x = L[c, s]; g = int(x[:, 10].argmax()); sent = [L[p, s, g, 1]+off[c]-off[p] for p in peers[c]]; got = [seen[c, p, s, g] for p in peers[c]]
            last = int(np.argmax(got)); go = x[g, 4]; t = {}
            b0, b1 = (st[c][use[s]], st[c][use[s]+1]) if use else (x[:, 0].min(), x[:, 13].max())
            late = max(0.0, min(sent[last], got[last])-go); allsum = x[:, 11].max()
            v = [x[:, 0].min()-b0, x[g, 0]-x[:, 0].min(), x[g, 3]-x[g, 0], go-x[g, 3], late, got[last]-go-late, x[g, 10]-got[last], allsum-x[g, 10], x[:, 13].max()-allsum, b1-x[:, 13].max()]
            rows[kind].append(v+[b1-b0, c, s])
            for k, y in (('cells sent after begin', x[g, 1]-x[g, 0]), ('first weights here after begin', x[g, 2]-x[g, 0]), ('first poll answered after waiting began', x[g, 5]-go), ('polls', x[g, 14]*25.0),
                         ('last store issued -> confirmed', (x[:, 13]-x[:, 12]).max())): extra.setdefault(k, []).append(y)
            for p in peers[c]:
                q = seen[c, p, s]-(L[p, s, :, 1]+off[c]-off[p]); w = L[p, s, :, 1]+off[c]-off[p] > x[:, 4]+0.2       # really awaited: sent after the wait began
                lat.setdefault((p, c), []).extend(q[w])
q3 = lambda v: '%7.2f %7.2f %7.2f' % tuple(np.percentile(v, (10, 50, 90))) if len(v) else '      -       -       -'
print(f'{len(steps)} steps, {N} sites per card')
for k, r in rows.items():
    if not r: continue
    r = np.array(r); print(f'{k}: {len(r)} site launches\n{"part":8} {"mean":>7} {"p10":>7} {"p50":>7} {"p90":>7}   us per step (mean x {N})')
    for i, p in enumerate(P+('whole',)): print(f'{p:8} {r[:, i].mean():7.2f} {q3(r[:, i])}   {r[:, i].mean()*N:7.0f}')
print('more (p10, p50, p90)'); [print(f'  {k:42} {q3(v)}') for k, v in extra.items()]
print('latency of the link when the receiver was really waiting, sender -> receiver: n, p10 p50 p90'); [print(f'  {a} -> {b}: {len(v):6} {q3(v)}') for (a, b), v in sorted(lat.items())]
