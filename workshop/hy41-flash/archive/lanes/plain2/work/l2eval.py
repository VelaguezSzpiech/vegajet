#!/usr/bin/env python3
"""l2eval.py LOG   Evaluates the RANGE tables (--stamp) of the arms base, @l2test, @l2test1, @l2test2 of one load.
Every (card, layer, stamped range) that ran with its OWN weights in level 2 against the same with OTHER weights in level 2 (another arm), and both against the base arm.
Rule set before the run: own at least 2.5 us under other per launch, else the idea is closed."""
import re, statistics as st, sys
v, cur = {}, None                                   # (from, block, layer, card, way) -> list of us
for l in open(sys.argv[1], errors='replace'):
    m = re.match(r'RANGE entry=\d+ arm=(\S+) case=(\S+) from=(\d+)', l)
    if m: cur = (m[1], int(m[3])); continue
    m = re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=\d+\s*$', l)
    if not m or not cur: continue
    p, way = m[2], 'base' if '@l2test' not in cur[0] else None
    for w in ('own_L2', 'other_L2', 'again'):
        if p.endswith('_'+w): p, way = p[:-len(w)-1], w
    for b in ('q_a+kv_a', 'ffn_first', 'ffn_out'):
        if way and p.startswith(b): v.setdefault((cur[1], b, int(m[1]), int(m[3]), way), []).append(float(m[4]))
if not v: sys.exit('no RANGE tables with these launches')
bad = 0
for at in sorted({k[0] for k in v}):
    for b in ('q_a+kv_a', 'ffn_first', 'ffn_out'):
        g = lambda way: {k[2:4]: st.mean(x) for k, x in v.items() if k[:2] == (at, b) and k[4] == way}
        base, own, other, again = map(g, ('base', 'own_L2', 'other_L2', 'again'))
        both = sorted(set(own) & set(other) & set(base))
        if len(both) < 60: print(f'{b} from {at}: only {len(both)} complete pairs, no verdict'); bad = 1; continue
        d = sorted(other[k]-own[k] for k in both); m = st.median(d)
        print(f'{b:10} from {at:5}  base {st.median(base[k] for k in both):6.2f}  other {st.median(other[k] for k in both):6.2f}  own {st.median(own[k] for k in both):6.2f}  saved: median {m:5.2f}, quarter to three quarters {d[len(d)//4]:.2f} to {d[3*len(d)//4]:.2f} ({len(both)} pairs)'
              + (f'  again against base {st.median(again[k]-base[k] for k in set(again) & set(base)):+.2f}' if again else '') + ('  OPEN: 2.5 us or more' if m >= 2.5 else '  CLOSED: under 2.5 us'))
sys.exit(bad)
