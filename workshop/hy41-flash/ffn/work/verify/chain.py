#!/usr/bin/env python3
"""Real rounds over the reference texts: from anchor a the next round starts at a + accepted + 1. All start offsets 0..7 averaged. Tokens MEASURED (CPU reference, exact drafts), times from forecast.py."""
import numpy as np, sys
from forecast import *
def cost(case, un): return {k: [step(case, k, U[un][str(k)] / 16, i)[0] for i in range(3)] for k in range(1, 5)}
def load(n):
    z = np.load(f'{D}/accept-{n}.npz'); return z['anchors'], np.cumprod(z['tokens'] == z['truth'], 1), z['conf']
def run(A, ok, conf, rule, c, draft, i):
    at = {int(a): j for j, a in enumerate(A)}; tok = us = rounds = 0
    for o in range(8):
        a = int(A[0]) + o
        while a <= A[-1]:
            if a not in at: a += 1; continue
            j = at[a]; L = rule(conf[j]); n = int(ok[j, :L].sum())
            tok += n + 1; us += draft + c[L + 1][i]; rounds += 1; a += n + 1
    return tok / rounds, 1e6 * tok / us
MAX = 3                                        # drafts used per round: at most 4 rows (coordinator); lane draft's step with three tokens
conf_rule = lambda t: (lambda q: int(np.cumprod(np.cumprod(q[:MAX]) >= t).sum()))
rules = [(f'k={k}', lambda q, k=k: k - 1) for k in range(2, MAX + 2)] + [(f'confidence {t}', conf_rule(t)) for t in (.3, .4, .5, .6, .7, .8, .9)]
GRID = [round(.2 + .05 * i, 2) for i in range(16)]
if __name__ == '__main__':
    for case, uns, drafts, note in (('short', ('draft_en:30-300', 'draft_code:30-300'), (3255, 1550), ''), ('long', ('long:1100-1250',) * 2, (3976, 1550), ' ASSUMPTION: accepted lengths of the short texts, step times and unions of position 1200')):
        T = {n: load(n) + (cost(case, un),) for n, un in zip(('draft_en', 'draft_code'), uns)}; base = 1e6 / ONE[case]
        for n, (A, ok, conf, c) in T.items():
            print(f'\n{n}, {case}: {len(A)} anchors, mean accepted of {MAX} {ok[:, :MAX].sum(1).mean():.2f}; plain {base:.0f} tok/s; step us k=1..4 {[round(c[k][1]) for k in range(1, 5)]}{note}')
            print(f'| rule | tokens per round | draft {drafts[0]} us | draft {drafts[1]} us |\n|---|---|---|---|')
            for name, r in rules:
                v = [[run(A, ok, conf, r, c, dr, i) for i in range(3)] for dr in drafts]
                print(f'| {name} | {v[0][0][0]:.2f} | ' + ' | '.join('/'.join(f'{x[1]:.0f}' for x in y) + f' ({(y[1][1]/base-1)*100:+.0f} %)' for y in v) + ' |')
        print(f'\nthreshold chosen on one text (expected cost), judged on the other, {case}\n| chosen on | judged on | draft us | threshold | tok/s low/expected/high cost | best possible there |\n|---|---|---|---|---|---|')
        for a, b in (('draft_en', 'draft_code'), ('draft_code', 'draft_en')):
            for dr in drafts:
                f = lambda n, t, i=1: run(*T[n][:3], conf_rule(t), T[n][3], dr, i)[1]
                t = max(GRID, key=lambda t: f(a, t)); best = max(GRID, key=lambda t: f(b, t)); v = [f(b, t, i) for i in range(3)]
                print(f'| {a[6:]} | {b[6:]} | {dr} | {t} | {v[0]:.0f}/{v[1]:.0f}/{v[2]:.0f} ({(v[1]/base-1)*100:+.0f} %) | {f(b, best):.0f} at {best} |')
