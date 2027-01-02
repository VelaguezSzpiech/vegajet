#!/usr/bin/env python3
"""launches.py [short|long]   every launch of one verify step with k = 2..4 rows, us per step (slowest card), against the live arm (split_r2, base of 06:00).
Sources: M = one-row block MEASURED in the step (r2-10.tsv, r2-400.tsv; stamp cost 1.85 us taken off, DERIVED); further rows: card = MEASURED alone on a card (rows1.log),
sim = simulator 8a40d2d72d96 (ESTIMATE), rule = kernel_model dense rule (ESTIMATE), count = bytes / rate (DERIVED), guess = ESTIMATE without a kernel."""
import collections, json, os, sys
D = os.path.dirname(os.path.abspath(__file__))
BASE = {'short': 8166., 'long': 8362.}                     # MEASURED token to token, new tokens (06:00, @ahead@card@send@site3)
FILE = {'short': 'r2-10.tsv', 'long': 'r2-400.tsv'}
U = json.load(open(f'{D}/unions.json')); UN = {'short': 'draft_en:30-300', 'long': 'long:1100-1250'}
PCIE = 6.85e3                                              # bytes per us, card 1, both peers over one x8 link (MEASURED earlier)
RULE = lambda mw, n: mw * .3937 + .688 * n                 # us per further row for mw million weights in n launches
def blocks(case):
    t, f, n = collections.Counter(), collections.Counter(), collections.Counter()
    for s in open(f'{D}/{FILE[case]}').read().splitlines()[1:]:
        w = s.split('\t'); t[w[1]] += float(w[3]); f[w[1]] += float(w[5]); n[w[1]] += 1
    return t, f, n
def card(a, b):                                            # a, b: (one row, k=2, k=3, k=4) of a window and a sparse layer, 30 and 12 layers
    return {k: 30 * (a[k - 1] - a[0]) + 12 * (b[k - 1] - b[0]) for k in (2, 3, 4)}
ATT_IN = card((29.36, 30.16, 31.01, 33.10), (20.16, 22.26, 23.89, 27.35)); OUT = card((24.17, 24.80, 25.54, 27.44), (13.05, 14.41, 15.08, 15.57))
FFN_OUT = {k: 41 * (v - 10.71) for k, v in ((2, 13.21), (3, 13.85), (4, 14.87))}
TILE = {k: 41 * (v - 17.45) for k, v in ((2, 21.44), (3, 27.30), (4, 33.98))}          # MEASURED rows3: walk12, live layout, products only
DOWN = {4: {k: v / 18.73 for k, v in ((2, 35.85), (3, 46.53), (4, 61.44))}, 3: {k: v / 17.58 for k, v in ((2, 29.47), (3, 40.91), (4, 49.02))}, 18: {k: v / 15.74 for k, v in ((2, 26.33), (3, 36.75), (4, 43.58))}}   # MEASURED rows2 (layers 24, 12) and rows3 (layer 5)
def rows(case):
    t, f, n = blocks(case); u = {k: U[UN[case]][str(k)] / 16 for k in (2, 3, 4)}
    gate_in = 30 * 29.36 + 12 * 20.16                      # gate + q_a + kv_a alone, MEASURED on the card: what is left of the four live launches is attention
    live = sum(t[x] for x in ('attend+gate', 'attend+gate+index_store', 'q_a+kv_a', 'q_a+kv_a+index_k')); fl = sum(f[x] for x in ('attend+gate', 'attend+gate+index_store', 'q_a+kv_a', 'q_a+kv_a+index_k'))
    e = lambda a: {k: (u[k] - 1) + a * (k - u[k]) for k in u}
    grow = (u[4] - 1) / (40 / 16 - 1)                      # the simulated lists had 41 and 39 distinct experts at k = 4
    down = {k: ((23 * DOWN[4][k] + 11 * DOWN[3][k] + 7 * DOWN[18][k]) / 41 - 1) * grow for k in u}
    gfl = (30 * (17.3 + 4.92) + 12 * (8.65 + 5.31)) * 1.0625e3 / 862
    many = lambda a, b, c, x=1.: {k: ((k - 1) * a * x, (k - 1) * b * x, (k - 1) * c * x) for k in u}
    three = lambda v, a, c: {k: (v[k] * a, v[k], v[k] * c) for k in u}
    att = (55., 105., 180.) if case == 'short' else (100., 359., 618.)
    site = 2 * 16384 / PCIE
    # launch(es) of the verify step, count, one row us, floor of one row, floor grows with, further rows {k: (low, mid, high)}, source, owner, state
    R = [('inputs, begin, embedding, act', 3, t['inputs'] + t['begin'] + t['act'], 0, 0, many(1, 3, 6), 'guess', 'synth', 'k data word + tokens of 4 rows'),
         ('engram rows, gather, engram_kv', 12, t['engram'] + t['engram_rows'] + t['engram_kv'], f['engram_kv'], 0, many(.17, .44, 1.1, RULE(94.4, 4) + 15), 'rule', 'q8 / ffn', 'rows kernel missing; reading up to 128 rows early: draft'),
         ('query_norm', 42, t['query_norm'], 0, 0, many(6, 15, 40), 'guess', 'split', 'rows as further lanes; missing'),
         ('gate + q_a + kv_a (+ index_k), 1 launch', 42, gate_in, gfl, 0, three(ATT_IN, .9, 1.2), 'card', 'ffn', 'rows_q8s8a DONE; needs in8 order in the plain step'),
         ('attention core (+ index store, scan, merge)', 42, max(live - gate_in, 0) + 42 * 1.6, fl - gfl, 0, many(*att), 'guess', 'attn / q8', 'MISSING: union of positions; store before scan'),
         ('q_b', 42, t['q_b'], f['q_b'], 0, many(.17, .44, 1.1, RULE(42 * 4.95, 42)), 'rule', 'attn, then ffn', 'rows form missing (last)'),
         ('k_b', 42, t['k_b'], f['k_b'], 0, many(.17, .44, 1.1, RULE(42 * 1.86, 42)), 'rule', 'attn, then ffn', 'rows form missing (last)'),
         ('values', 42, t['values'], f['values'], 0, many(.17, .44, 1.1, RULE(30 * 2.88 + 12 * 1.44, 42)), 'rule', 'attn, then ffn', 'rows form missing (last)'),
         ('out', 42, t['out'], f['out'], 0, three(OUT, .9, 1.2), 'card', 'ffn', 'rows_q8s16 / s8 DONE'),
         ('mixing site before the FFN', 42, t['site_ffn'], f['site_ffn'], 0, many(42 * 3.2, 42 * 3.44, 42 * 3.9), 'count', 'split', 'BUILT, bits equal on the CPU for 1 to 4 rows (site-rows-sim.log); no card run'),
         ('ffn_first: router + u', 41, t['ffn_first'], f['ffn_first'], 0, three(TILE, .95, 1.1), 'card', 'ffn', 'rows_walk12 DONE, live layout'),
         ('choice of 16 per row', 41, t['ffn_in'], 0, 0, many(41 * .6, 41 * 1.23, 41 * 2.5), 'count', 'split', 'MISSING: one group per row; 2 x 4.2 KB per row'),
         ('list of distinct experts (new launch)', 41, 0, 0, 0, {k: (41 * 2., 41 * 3.5, 41 * 6.) for k in u}, 'guess', 'ffn', 'host form dr_list exists; as tail of the choice if it can'),
         ('experts gate/up', 41, t['expert_gate/up'], f['expert_gate/up'], 1, {k: tuple(t['expert_gate/up'] * e(a)[k] for a in (0., .15, .35)) for k in u}, 'rule', 'balance, then ffn', 'MISSING; writes split activations + boost for down'),
         ('experts down', 41, t['expert_down'], f['expert_down'], 1, {k: tuple(t['expert_down'] * down[k] * x for x in (.95, 1., 1.1)) for k in u}, 'card', 'ffn', 'down_rows DONE, all three formats'),
         ('ffn_out', 41, t['ffn_out'], f['ffn_out'], 0, three(FFN_OUT, .9, 1.2), 'card', 'ffn', 'rows_lane8 DONE'),
         ('layer 0 FFN: gate, up, down', 3, t['dense_gate'] + t['dense_up'] + t['dense_down'], f['dense_gate'] * 3, 0, many(.17, .44, 1.1, RULE(42.6, 3)), 'rule', 'ffn', 'rows form missing (last)'),
         ('mixing site after the FFN, close', 42, t['site_attn'] + t['close'], f['site_attn'] + f['close'], 0, many(42 * 3.2, 42 * 3.44, 42 * 3.9), 'count', 'split', 'as above; close writes k rows before the first is read'),
         ('site_head, head, argmax', 3, t['site_head'] + t['head'] + t['argmax'], f['head'], 0, many(.17, .44, 1.1, RULE(123.9, 1) + 4), 'rule', 'draft / ffn', 'k screens, exact rows by union; confidence compare on the host')]
    return R, u
def step(case, k, i):
    return BASE[case] + (sum(r[5][k][i] for r in rows(case)[0]) if k > 1 else 0.)
def show(case):
    R, u = rows(case); one = sum(r[2] for r in R); W = collections.Counter()
    print(f'\n### {case}: base {BASE[case]:.0f} us MEASURED token to token; experts read x ' + ' / '.join(f'{u[k]:.2f}' for k in u) + ' at k = 2 / 3 / 4\n')
    print('| launch of the verify step | n | one row | floor k=4 | +k=2 | +k=3 | +k=4 (low to high) | source | owner | state |\n|---|---|---|---|---|---|---|---|---|---|')
    for n, c, o, fl, g, m, s, w, st in R:
        F = fl * (u[4] if g else 1); print(f'| {n} | {c} | {o:.0f} | {F:.0f} | {m[2][1]:.0f} | {m[3][1]:.0f} | {m[4][1]:.0f} ({m[4][0]:.0f} to {m[4][2]:.0f}) | {s} | {w} | {st} |')
        W[s] += m[4][1]
    print(f'| two launches more than live in place of joined ones, host, stamps, skew |  | {BASE[case] - one:.0f} |  |  |  |  | difference to the base |  |  |')
    print(f'| **sum** | {sum(r[1] for r in R)} | {BASE[case]:.0f} |  | ' + ' | '.join(f'{sum(r[5][k][1] for r in R):.0f}' for k in (2, 3)) + f' | {sum(r[5][4][1] for r in R):.0f} ({sum(r[5][4][0] for r in R):.0f} to {sum(r[5][4][2] for r in R):.0f}) |  |  |  |')
    print('\nfurther us at k = 4 by source: ' + ', '.join(f'{a} {b:.0f}' for a, b in W.most_common()))
    print('step, us low / expected / high: ' + '; '.join(f'k={k} ' + ' / '.join(f'{step(case, k, i):.0f}' for i in range(3)) for k in (2, 3, 4)))
if __name__ == '__main__':
    for c in sys.argv[1:] or ('short', 'long'): show(c)
