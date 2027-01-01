#!/usr/bin/env python3
"""nudge_report.py ARM...: distance of each arm to base, divided by the distance of the one-bit control, over six short texts (nudge.sh).
Values: caches (kv_cmpr, k_pe: FP32 before rounding to the FP16 cache, all 42 layers), last hidden row, logits. Rule: at most 3 times the control."""
import sys, numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/pq/src/tools'); import hy41_golden as g
O = '/srv/ai/work/hy41-pq/nudge/'; C = ['en', 'de', 'code', 'tool', 'long_a', 'long_b']
def load(a, c):
    e = {}
    for l in open(O+a+'/'+c+'.experts.tsv').read().splitlines()[1:]:
        t = l.split('\t'); e[int(t[0]), int(t[1])] = frozenset(t[3:])
    return g.read(O+a+'/'+c+'.hyg'), e
def dist(A, B):
    r = {}; first = None
    for n in ('kv_cmpr', 'k_pe', 'ffn_out', 'result_norm', 'logits'):
        v = []; bits = []
        for k in A:
            if k[0] == n and k in B:
                a, b = A[k].astype(np.float64).ravel(), B[k].astype(np.float64).ravel(); v.append(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-300))
        r[n] = np.array(v)
    return r
base = {c: load('base', c) for c in C}; res = {}
for arm in sys.argv[1:]:
    al = {k: [] for k in ('kv_cmpr', 'k_pe', 'ffn_out', 'result_norm', 'logits')}; top = n = ex = m = 0; per = []
    for c in C:
        X, e = load(arm, c); d = dist(base[c][0], X); per.append(np.sqrt(np.mean(d['logits']**2)))
        for k in al: al[k].append(d[k])
        for k in X:
            if k[0] == 'argmax': n += 1; top += int(X[k][0]) != int(base[c][0][k][0])
        for k in e: m += 1; ex += e[k] != base[c][1][k]
    res[arm] = {k: np.concatenate(v) for k, v in al.items()}
    print(f'{arm:6} best token differs {top} of {n}; expert set differs {ex} of {m} (layer, token)'); print('       ' + '  '.join(f'{k}: rms {np.sqrt(np.mean(v**2)):.2e} median {np.median(v):.2e}' + (f' = {np.sqrt(np.mean(v**2))/np.sqrt(np.mean(res["nudge"][k]**2)):.2f} / {np.median(v)/np.median(res["nudge"][k]):.2f} x control' if 'nudge' in res and arm != 'nudge' else '') for k, v in res[arm].items()))
    print('       logits rms per text: ' + ' '.join(f'{c} {p:.2e}' for c, p in zip(C, per)))
