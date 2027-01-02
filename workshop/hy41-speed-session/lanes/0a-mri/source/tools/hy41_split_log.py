#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_split_log.py DIR/split.log   Waits and latency of the split_q exchange from the kernels' own clocks (@log), per kind of layer and range of positions.
wait       split_norm begins -> all cells there (one clock, no assumption)
hidden     split_norm begins - last own tile sent (one clock): how long the gate tiles covered the exchange
late       last tile of a peer sent -> all its cells seen by split_norm, for peers that split_norm really waited for (two clocks: offset per step from the
           fastest exchange in both directions, so a difference between the directions of the link stays hidden in it)
behind     last tile of the slowest peer sent - split_norm begins here: imbalance of the cards; the rest of a wait is latency. Numbers in us, 25 MHz clock."""
import sys
import numpy as np
W, L, SENT, NORM = 64, 42, 14, 32
raw = np.fromfile(sys.argv[1], dtype=np.uint8); rec = 16 + L*W*8; assert len(raw) % rec == 0, len(raw) % rec
raw = raw.reshape(-1, rec); head = raw[:, :16].copy().view('<u4'); log = raw[:, 16:].copy().view('<u8').reshape(-1, L, W).astype(np.int64)
steps = {}
for h, t in zip(head, log): steps.setdefault((int(h[0]), int(h[1]), int(h[3])), {})[int(h[2])] = t
def tiles(l, c): return SPARSE[c] if l in SP else WINDOW[c]
WINDOW, SPARSE = (4, 10, 11), (7, 6, 14)
SP = {l for l in range(L) if all(np.count_nonzero(s[0][l, SENT:SENT+14]) == 7 for s in list(steps.values())[:1])}
print(f'{len(steps)} steps, {len(SP)} sparse layers: {sorted(SP)}')
out = {}
for (e, pos, stamped), card in steps.items():
    if len(card) != 3: continue
    t = np.stack([card[c] for c in range(3)]) / 25.0          # [card][layer][word] in us
    begin, there = t[:, :, NORM], t[:, :, NORM+1]
    sent = np.stack([[t[c, l, SENT:SENT+tiles(l, c)].max() for l in range(L)] for c in range(3)])
    seen = np.zeros((3, 3, L))                                 # [receiver][sender][layer]: the last of its tiles
    for c in range(3):
        for l in range(L):
            at = NORM + 2
            for p in (q for q in range(3) if q != c): seen[c, p, l] = t[c, l, at:at+tiles(l, p)].max(); at += tiles(l, p)
    # offset o[c] of each clock against card 0: fastest c <- p and p <- c
    fast = lambda c, p: np.min(seen[c, p] - sent[p])
    off = [0.0] + [(fast(c, 0) - fast(0, c)) / 2 for c in (1, 2)]
    for l in range(L):
        for c in range(3):
            peers = [p for p in range(3) if p != c]
            last = {p: sent[p, l] + off[c] - off[p] for p in peers}      # on the clock of c
            k = ('sparse' if l in SP else 'window', '<200' if pos < 200 else '>=200', stamped)
            r = out.setdefault(k, {}).setdefault(c, dict(wait=[], hidden=[], late=[], behind=[], first=[]))
            r['wait'].append(there[c, l] - begin[c, l]); r['hidden'].append(begin[c, l] - sent[c, l]); r['first'].append(sent[c, l] - t[c, l, 0:tiles(l, c)].min())
            r['behind'].append(max(last.values()) - begin[c, l])
            for p in peers:
                if seen[c, p, l] > begin[c, l] + 0.2: r['late'].append(seen[c, p, l] - last[p])
q = lambda v: '%6.2f %6.2f %6.2f' % tuple(np.percentile(v, (10, 50, 90))) if len(v) else '     -      -      -'
print('layers  position stamped card  n     wait p10/50/90        tiles sent within     hidden                behind                late (n)')
for k in sorted(out):
    for c in range(3):
        r = out[k][c]; print(f"{k[0]:7} {k[1]:8} {k[2]:7} {c:4} {len(r['wait']):5}  {q(r['wait'])}  {q(r['first'])}  {q(r['hidden'])}  {q(r['behind'])}  {q(r['late'])} ({len(r['late'])})")
for k in sorted(out):
    n = len(SP) if k[0] == 'sparse' else L - len(SP)
    print(f"{k[0]} {k[1]} stamped {k[2]}: mean wait of the slowest card {np.mean(np.max([out[k][c]['wait'] for c in range(3)], axis=0)):.2f} us a layer, {n} layers a step")
