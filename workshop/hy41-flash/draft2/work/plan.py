#!/usr/bin/env python3
"""plan.py   the merged verify pass, us per pass on the slowest card. One row: MEASURED trace real24 (position 8 / 1090), attention launches of the live arm (+lin): simulated.
Further rows: CARD = kernel measured alone (lane ffn), SIM = simulator x 1.35 (card / simulator at k = 4 was 1.26 to 1.38), RULE / COUNT / GUESS from ffn/work/verify/launches.py."""
import collections, contextlib, io, json, os, sys
R = '/srv/dev/projects/hy41-flash/'; sys.argv = ['x']; sys.path.insert(0, R + 'ffn/work/verify')
with contextlib.redirect_stdout(io.StringIO()): import launches as L
def trace(f):
    t = collections.Counter(); n = collections.Counter()
    for s in open(R + 'synth/work/blocks/' + f).read().splitlines()[1:]:
        w = s.split('\t'); t[w[1]] += float(w[3]); n[w[1]] += 1
    return t, n
def sim(layer, pos):
    v = collections.defaultdict(list)
    for s in open(f'{R}draft2/work/rm/sim-{layer}-{pos}.log'):
        w = s.split()
        if w and w[0].startswith('vj_hy41_rm'): v[w[0]].append((int(w[1]), float(w[3])))
    return {k: [t for _, t in sorted(x)] for k, x in v.items()}
BASE = {'short': 7760., 'long': 8213.}                      # rows3, base arm, new tokens on the cards, MEASURED
if __name__ == '__main__':
    for case, f, pos in (('short', 'real24-8.tsv', 14), ('long', 'real24-1090.tsv', 1200)):
        t, n = trace(f); W, S = sim(30, pos), sim(1, pos); old, u = L.rows(case); o = {r[0]: r for r in old}
        if '-v' in os.environ.get('V', ''): print(dict(t))
        rows = []
        def add(name, one, extra, src, state): rows.append((name, one, extra, src, state))
        for k, name in (('vj_hy41_rm_in4', 'q_a + kv_a + index_k'), ('vj_hy41_rm_qk', 'q_b, k_b, query, cache row'), ('vj_hy41_rm_core', 'attention core + gate + index store'), ('vj_hy41_rm_val', 'values')):
            one = 30 * W[k][0] + 12 * S[k][0]; add(name, one, {q: 1.35 * (30 * (W[k][q - 1] - W[k][0]) + 12 * (S[k][q - 1] - S[k][0])) for q in (2, 3, 4)}, 'SIM', 'kernel simulated, bits equal; engine code written, not built')
        mid = lambda name: {q: o[name][5][q][1] for q in (2, 3, 4)}
        add('out', o['out'][2], mid('out'), 'CARD', 'built, replay PASS (rows5)'); add('ffn_out', o['ffn_out'][2], mid('ffn_out'), 'CARD', 'built, replay PASS (rows5)')
        a, b = o['mixing site before the FFN'], o['mixing site after the FFN, close']
        site = sum(t[x] for x in t if 'site' in x or x == 'close'); add('mixing sites', site, {q: a[5][q][1] + b[5][q][1] for q in (2, 3, 4)}, 'COUNT', 'live in @k (one launch for all rows)')
        add('router + u (split_first2)', t['ffn_first'], mid('ffn_first: router + u'), 'CARD', 'MISSING: ffn walk12 has the products, not the cells')
        add('top 16 + shared gate/up', t['ffn_in'], mid('choice of 16 per row'), 'COUNT', 'MISSING')
        gu, dn = o['experts gate/up'], o['experts down']
        g4 = {q: 1.3 * 41 * v - gu[2] for q, v in ((2, 50.), (3, 67.), (4, 82.))}
        add('experts gate/up', gu[2], g4, 'SIM', 'kernel simulated, bits equal, NO gain over single launches; faster form needs gu64')
        add('experts down', dn[2], mid('experts down'), 'CARD', 'kernel measured alone; only useful with the list'); add('list of distinct experts', 0, mid('list of distinct experts (new launch)'), 'GUESS', 'kernel PASS on the CPU')
        rest = ('inputs, begin, embedding, act', 'engram rows, gather, engram_kv', 'layer 0 FFN: gate, up, down', 'site_head, head, argmax')
        add('Engram, head, layer 0, inputs', sum(o[r][2] for r in rest), {q: sum(o[r][5][q][1] for r in rest) for q in (2, 3, 4)}, 'RULE', 'MISSING')
        one = sum(r[1] for r in rows); add('rest to the measured base', BASE[case] - one, {2: 0, 3: 0, 4: 0}, 'diff', '')
        print(f'\n{case}: | block | one row | 4 single (upper bound) | merged k=4 | gain | +k=2 | +k=3 | source | state')
        for name, x, e, src, st in rows:
            single = 4 * x if name not in ('mixing sites', 'list of distinct experts', 'rest to the measured base') else x + e[4]
            print(f'| {name} | {x:.0f} | {single:.0f} | {x + e[4]:.0f} | {single - x - e[4]:.0f} | {e[2]:.0f} | {e[3]:.0f} | {src} | {st} |')
        print('pass, merged:', {k: round(BASE[case] + sum(r[2][k] for r in rows)) for k in (2, 3, 4)}, ' 4 single:', round(sum(4 * r[1] if r[0] not in ('mixing sites', 'list of distinct experts', 'rest to the measured base') else r[1] + r[2][4] * (r[0] != 'list of distinct experts') for r in rows)), ' floor of the reads at k=4:', round(sum(r[3] * (u[4] if r[4] else 1) for r in old)), f'one-row sum {one:.0f}')
