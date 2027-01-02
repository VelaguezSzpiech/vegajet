#!/usr/bin/env python3
"""fromjson.py SIM.json   further row of the five products at k = 2..4 from the simulator's own time per kernel (no host clock)."""
import json, sys
D = json.load(open(sys.argv[1])); print('simulator', D['model'])
K = {(n.split('@')[0], int(n.split('@')[1])): v['us'] for n, v in D['kernels'].items()}
# product: layers, one-row kernel, k-row kernel, (groups one, groups k)
P = [('out window', 30, 'vj_hy41_q8s_one_l16', 'q8s16', 48, 48), ('out sparse', 12, 'vj_hy41_q8s_one_l8', 'q8s8', 48, 48), ('attn in window', 30, 'vj_hy41_q8s_in8', 'q8s8a', 113, 113), ('attn in sparse', 12, 'vj_hy41_q8s_in8', 'q8s8a', 71, 71), ('ffn_in', 41, 'vj_hy41_ffn_in', 'lane12', None, 48), ('ffn_out', 41, 'vj_hy41_q8_row1_nb8', 'lane8', None, 48)]
get = lambda n, g: next(v for (a, b), v in K.items() if a.removesuffix('.kd') == n and (g is None or b == g))
tot = [0] * 5
for n, l, one, kn, g1, gk in P:
    t = [get(one, g1)] + [get(f'vj_hy41_rows_{kn}_k{k}', gk) for k in (1, 2, 3, 4)]
    for i, x in enumerate(t): tot[i] += l * x
    print(f'{n:15s} one {t[0]:6.2f} | ' + ' '.join(f'k{k} {t[k]:6.2f}' for k in (1, 2, 3, 4)))
print('us per step one %.0f | k1 %.0f k2 %.0f k3 %.0f k4 %.0f | further row at k = 4: %.0f' % (*tot, (tot[4] - tot[0]) / 3))
