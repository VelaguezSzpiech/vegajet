#!/usr/bin/env python3
"""card_vs_sim.py CARD.log SIM.json   MEASURED against the simulator per kernel; group counts are those of the probe."""
import json, re, sys
D = json.load(open(sys.argv[2])); K = {}
for n, v in D['kernels'].items(): a, g = n.split('@'); K[a, int(g)] = v['us']
G = {(14, 'out'): 48, (14, 'gate'): 88, (14, 'q_a+kv_a'): 25, (14, 'gate/8'): 88, (14, 'q_a../8'): 25, (14, 'attn_in/8'): 113, (14, 'ffn_in'): 48, (14, 'ffn_out'): 48, (9, 'out'): 48, (9, 'gate'): 44, (9, 'q_a+kv_a+ik'): 27, (9, 'gate/8'): 44, (9, 'q_a../8'): 27, (9, 'attn_in/8'): 71}
KN = {'gate': 'q8s4', 'q_a+kv_a': 'q8s4', 'q_a+kv_a+ik': 'q8s4', 'gate/8': 'q8s8a', 'q_a../8': 'q8s8a', 'attn_in/8': 'q8s8a', 'ffn_in': 'lane12', 'ffn_out': 'lane8'}
print(f"simulator {D['model']}; card MEASURED\nlayer product          one row        k=1          k=2          k=3          k=4     (card/sim us)"); row = {}
for x in open(sys.argv[1]):
    if m := re.match(r'MEASURED layer (\d+) (\S+)\s+(?:one row (\S+)|k=(\d))\s+([\d.]+) us', x):
        l, p, one, k, us = int(m[1]), m[2], m[3], m[4], float(m[5]); g = G[l, p]
        n = one or f"vj_hy41_rows_{KN.get(p) or ('q8s16' if l == 14 else 'q8s8')}_k{k}"
        s = K.get((n, g)) or next((v for (a, b), v in K.items() if a == n and one), None)
        row.setdefault((l, p), []).append((us, s))
for (l, p), r in row.items(): print(f'{l:3d}  {p:12s} ' + ' '.join(f'{u:6.2f}/{s:5.2f}' if s else f'{u:6.2f}/  -  ' for u, s in r))
e = [(u / s - 1) for (l, p), r in row.items() if p != 'ffn_in' for u, s in r if s]
print(f'without ffn_in: mean card/sim - 1 = {100*sum(e)/len(e):+.1f} %, mean of absolute values {100*sum(map(abs,e))/len(e):.1f} %, range {100*min(e):+.1f} to {100*max(e):+.1f} %, {len(e)} kernels')
