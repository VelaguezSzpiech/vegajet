#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_split_r_log.py DIR/split_r.log   Part B from the kernels' own clocks (split_r@log), unstamped steps, us, per kind of layer and card.
send     first group of split_first begins -> first / median / last group has sent (one clock): do the groups of 8 rows send early?
gap      last own group has sent -> split_pick begins (one clock)
wait     split_pick begins -> all cells there (one clock); floor: the same where every peer had sent everything over 3 us before
choice   all cells there -> ids and slots written (one clock)
late     block sent -> seen, only blocks seen later than floor + 0.5 us after split_pick began (two clocks: offset per step from the fastest block in both directions)
total    first group begins -> slots written, slowest card of each layer: to be compared with ffn_in of today; the shared product beside it is NOT in here."""
import sys
import numpy as np
L = 42
size = __import__('os').path.getsize(sys.argv[1]); big = size % (16 + L * 832 * 8) == 0          # 384 words a layer until splitr_trace1
W, SENT, PICK, SEEN = (832, 320, 640, 648) if big else (384, 88, 176, 184)
SP = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
N = [(168 + 520) // 8, (168 + 520) // 8, (176 + 496) // 8]
rec = 16 + L * W * 8
raw = np.memmap(sys.argv[1], np.uint8, 'r'); assert raw.size and raw.size % rec == 0, raw.size % rec
raw = raw.reshape(-1, rec)
steps = {}
for i in range(len(raw)):
    h = raw[i, :16].copy().view('<u4')
    if h[1] and not h[3]: steps.setdefault((int(h[0]), int(h[1])), {})[int(h[2])] = i
out, lat, tot, slow, today = {}, {}, {}, {}, {}
for (_, pos), cards in steps.items():
    if len(cards) != 3: continue
    t = np.stack([raw[cards[c], 16:].copy().view('<u8').reshape(L, W) for c in range(3)]).astype(np.int64) / 25.0
    if not t[0, 1, SEEN]:                                      # vj_hy41_ffn_early_log: today's launch, one clock per card, groups in queue order (router first)
        for l in range(1, L):
            for c in range(3):
                g = int(np.count_nonzero(t[c, l, :SENT])); b, e = t[c, l, :g], t[c, l, SENT:SENT + g]
                today.setdefault('sparse' if l in SP else 'window', []).append((e.max() - b.min(), t[c, l, PICK] - b.min(), t[c, l, PICK + 2] - t[c, l, PICK], max(e.max(), t[c, l, PICK + 2]) - b.min(), t[c, l, PICK + 2] - e.max(), np.median(e - b)))
        continue
    beg = [t[c, :, :N[c]] for c in range(3)]; sent = [t[c, :, SENT:SENT + N[c]] for c in range(3)]
    seen = {}
    for c in range(3):
        at = SEEN
        for p in (q for q in range(3) if q != c): seen[c, p] = t[c, :, at:at + N[p]]; at += N[p]
    assert all((x[1:] > 0).all() for x in beg + sent + list(seen.values()))
    fast = lambda c, p: np.min(seen[c, p][1:] - sent[p][1:])
    off = [0.0] + [(fast(c, 0) - fast(0, c)) / 2 for c in (1, 2)]
    for l in range(1, L):
        k = ('sparse' if l in SP else 'window', '<200' if pos < 200 else '>=200')
        w3, t3 = [], []
        for c in range(3):
            b0, pb, pa, pe = beg[c][l].min(), t[c, l, PICK], t[c, l, PICK + 1], t[c, l, PICK + 2]
            r = out.setdefault(k + (c,), {x: [] for x in ('send0', 'send50', 'send', 'gap', 'wait', 'floor', 'choice', 'behind')})
            last = max(sent[p][l].max() + off[c] - off[p] for p in range(3) if p != c)
            r['send0'].append(sent[c][l].min() - b0); r['send50'].append(np.median(sent[c][l]) - b0); r['send'].append(sent[c][l].max() - b0)
            r['gap'].append(pb - sent[c][l].max()); r['wait'].append(pa - pb); r['choice'].append(pe - pa); r['behind'].append(last - pb)
            if last < pb - 3: r['floor'].append(pa - pb)
            w3.append(pa - pb); t3.append(pe - b0)
            for p in range(3):
                if p == c: continue
                m = seen[c, p][l] > pb + 3.4
                if m.any(): lat.setdefault((p, c), []).append(np.median((seen[c, p][l] - (sent[p][l] + off[c] - off[p]))[m]))
        slow.setdefault(k, []).append(max(w3)); tot.setdefault(k, []).append(max(t3))
q = lambda v: '%5.2f %5.2f %5.2f' % tuple(np.percentile(v, (10, 50, 90))) if len(v) else '    -     -     -'
print(f'{len(steps)} unstamped steps')
print('layers  position card  n      sent: first / half / last (medians)  gap p10/50/90       wait                floor (n)                  choice              last peer behind')
for k in sorted(out):
    r = out[k]; print(f"{k[0]:7} {k[1]:8} {k[2]:4} {len(r['wait']):6}  {np.median(r['send0']):5.2f} {np.median(r['send50']):5.2f} {np.median(r['send']):5.2f}                    {q(r['gap'])}  {q(r['wait'])}  {q(r['floor'])} ({len(r['floor'])})  {q(r['choice'])}  {q(r['behind'])}")
for k in sorted(lat): print(f'sender {k[0]} -> receiver {k[1]}: awaited block sent -> seen {q(lat[k])} (n {len(lat[k])})')
for k in sorted(tot): print(f"{k[0]} {k[1]}: slowest card a layer, mean: wait {np.mean(slow[k]):.2f}, first group begins -> slots written {np.mean(tot[k]):.2f}")
for k in sorted(today):
    print(f"{k} today's ffn_early, us p10/50/90 (n {len(today[k])}):")
    for name, v in zip(('first group begins -> last rows written', 'first group begins -> choice begins', 'choice', 'first group begins -> everything done', 'choice ends after the last rows (below 0: hidden)', 'one group begins -> its rows written'), np.array(today[k]).T): print(f'  {name:50} {q(v)}')
