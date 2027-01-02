#!/usr/bin/env python3
"""ESTIMATE of the verify step with k rows: MEASURED one-row blocks (real19trace) + cost of every further row.
low/mid/high = optimistic, expected, pessimistic value of the terms without a k-row measurement. Dense products of up to 4 rows: simulator."""
import json, sys, os
D = os.path.dirname(os.path.abspath(__file__))
U = json.load(open(f'{D}/unions.json'))
def table(f):
    r = {}
    for s in open(f'{D}/{f}'):
        w = s.split()
        if len(w) == 10 and w[1].isdigit(): r[w[0]] = (int(w[1]), float(w[2]))
    return r
B = {'short': table('blocks8.txt'), 'long': table('blocks1090.txt')}
ONE = {'short': 8642., 'long': 9159.}          # MEASURED token to token, new tokens
ROW, FIX = 3.937e-7, 0.688                     # engine.kernel_model dense FP32: us per weight and further row, us per further row (error 10 %)
M = 1e6
DENSE = {'ffn_in': 41 * [6.29], 'ffn_out': 41 * [6.29], 'out': 30 * [17.3] + 12 * [8.65], 'gate': 30 * [17.3] + 12 * [8.65], 'values': 30 * [2.88] + 12 * [1.44],
         'q_a+kv_a': 30 * [4.92] + 12 * [5.31], 'q_b': 42 * [4.95], 'k_b': 42 * [1.86], 'head': [123.9], 'engram_kv': 4 * [23.6], 'layer 0 FFN': 3 * [14.2]}
# out, gate + q_a + kv_a (+ index_k) in one launch, ffn_in products, ffn_out: simulator, rows/sim3.log, base and k rows in the same run, us per step
SIM = {1: 3300., 2: 3544., 3: 3673., 4: 3881.}
FOUR = ('ffn_in', 'ffn_out', 'out', 'gate', 'q_a+kv_a')
SIM_LOW = 161.                                 # per further row, k = 4, from the bare kernel times of the same run
def dense_more(k, i):                          # all further rows together; i = low, mid, high (high: k-row kernels 10 % slower than simulated, base not)
    rest = sum(v for n, v in dense.items() if n not in FOUR) * (.63, 1., 1.1)[i]
    if k not in SIM: return (k - 1) * sum(dense.values()) * (.63, 1., 1.1)[i]
    return (k - 1) * rest + ((k - 1) * SIM_LOW, SIM[k] - SIM[1], 1.1 * SIM[k] - SIM[1])[i] if k > 1 else 0.
dense = {n: sum(w * M * ROW + FIX for w in ws) for n, ws in DENSE.items()}
def row(case):                                 # us per further row: name -> (low, mid, high)
    d = sum(dense.values())
    a = {'short': (55., 105., 180.), 'long': (100., 359., 618.)}[case]
    # low: FP32 arithmetic alone; mid: prefill's 64-row score + values, per row, MEASURED; high: one-row core time again for each row
    return {'dense': (d * .63, d, d * 1.1), 'attention': a, 'sites': (84 * 1.5, 84 * 2.5, 84 * 4.), 'exchange': (0., 84 * 2.4, 84 * 4.8), 'other': (30., 48., 80.)}
ALPHA = (0., .15, .35)                         # cost of one more row on an expert already read, share of a whole expert
import launches as _L
ONE = dict(_L.BASE)                            # base of 06:00; the list of launches (launches.py) is the only source of step times since 10:10
def step(case, k, union, i):                   # union: experts read against one row; the list uses its own text, corrected here by the difference
    rows, u = _L.rows(case); base = _L.BASE[case]
    if k == 1: return base, 0., {}
    if k > 4: raise ValueError('no more than 4 rows planned')
    r = {x[0]: x[5][k][i] for x in rows}; g = (union - 1) / (u[k] - 1)
    e = sum(v * g for n, v in r.items() if n.startswith('experts'))
    r = {n: v for n, v in r.items() if not n.startswith('experts')}
    return base + e + sum(r.values()), e, r
if __name__ == '__main__':
    print('dense, us per further row:', {n: round(v) for n, v in dense.items()}, 'sum', round(sum(dense.values())))
    print(json.dumps(U)[:300])
    import numpy as np
    COST = {}
    for case, un in (('short', 'draft_en:30-300'), ('long', 'long:1100-1250')):
        print(f'\n== {case}: union from {un}, us, low / expected / high; expected split into parts')
        for k in (1, 2, 3, 4):
            v = [step(case, k, U[un][str(k)] / 16, i) for i in range(3)]; COST[case, k] = [x[0] for x in v]
            print(f'k={k} {v[0][0]:7.0f} {v[1][0]:7.0f} {v[2][0]:7.0f} | experts +{v[1][1]:.0f} ' + ' '.join(f'{n} +{x:.0f}' for n, x in v[1][2].items()))
    for case, dr in (('short', 3255), ('short', 1550), ('long', 3976), ('long', 1550)):
        print(f'\n== {case}, draft {dr} us, plain step {ONE[case]:.0f} us = {1e6/ONE[case]:.0f} tok/s: tokens per round needed to break even (low/expected/high), tok/s at n tokens per round (expected)')
        for k in (2, 3, 4):
            c = COST[case, k]
            print(f'k={k} need ' + '/'.join(f'{(x+dr)/ONE[case]:.2f}' for x in c) + ' | ' + ' '.join(f'n={n}:{1e6*n/(c[1]+dr):.0f}' for n in range(1, k + 1)))
    for n in sys.argv[1:]:
        z = np.load(n); ok = np.cumprod(z['tokens'] == z['truth'], 1); K = len(ok)
        print(f'\n== {n}: {K} anchors, MEASURED accepted drafts, mean of 7: {ok.sum(1).mean():.2f}')
        for case, dr in (('short', 3255), ('short', 1550), ('long', 3976), ('long', 1550)):
            o = []
            for k in range(2, 5):
                e = 1 + ok[:, :k-1].sum(1).mean(); o.append(f'k={k}: {e:.2f} tok ' + '/'.join(f'{1e6*e/(COST[case,k][i]+dr):.0f}' for i in (0, 1, 2)))
            print(case, dr, '| fixed k, tok/s low/expected/high |', '; '.join(o))
            for th in (.2, .3, .4, .5, .6, .7, .8):          # length by confidence: stop before the first draft whose running product falls below th
                p = np.cumprod(z['conf'], 1) >= th; L = np.minimum(np.cumprod(p, 1).sum(1), 3)
                e = 1 + np.array([ok[i, :l].sum() for i, l in enumerate(L)])
                t = [sum(COST[case, l + 1][i] for l in L) + dr * K for i in range(3)]
                print(f'    conf {th}: k mean {1+L.mean():.2f} tokens {e.mean():.2f} tok/s ' + '/'.join(f'{1e6*e.sum()/x:.0f}' for x in t))
