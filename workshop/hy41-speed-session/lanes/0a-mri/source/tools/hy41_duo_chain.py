#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_duo_chain.py WAVE0 [WAVE1 WAVE2]   The critical chain of vj_hy41_site4_send64_duo from its timelines, every poll of the group sums but one taken out (the simulator repeats them because its
threads run one after another): own part until the lines are asked for | lines there -> sums of the group out (latest wave) | one trip | cells there -> last instruction. Medians over the groups, us."""
import sys, statistics as st
def groups(f):
    G = {}
    for l in open(f):
        a, t = l.rstrip('\n').split('\t'); g, _, s, n = a.split(); G.setdefault(int(g), []).append((int(s)/1725, int(n)/1725, t))
    return [r for g, r in sorted(G.items()) if g < 8]
P = lambda r: [i for i, x in enumerate(r) if 'global_load_dwordx4' in x[2] and 'glc' in x[2]]; S = lambda r: max(x[0] for x in r if 'global_store_dwordx4' in x[2] and 'glc' in x[2])
w = [groups(f) for f in sys.argv[1:]]
ask = st.median(r[P(r)[0]][0] for r in w[0]); there = st.median(r[P(r)[1]+1][1] for r in w[0]); out = max(S(r) for q in w for r in q)
trip = there-ask; tail = st.median(r[-1][1]-r[P(r)[-1]+1][1] for r in w[0])
print(f'own part {ask:.2f} | lines there {there:.2f} -> sums out {out:.2f} = {out-there:.2f} | one trip {trip:.2f} | scalars and stores {tail:.2f} | from the last line to the end {out-there+trip+tail:.2f} us')
