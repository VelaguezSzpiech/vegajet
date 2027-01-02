#!/usr/bin/env python3
"""sheet.py [CARD]   Time sheet of today's draft step: launches in order, bytes read (DERIVED from the shapes), simulator, link share, old measured value."""
import json, glob, re, sys, os
D = os.path.dirname(os.path.abspath(__file__)); c = int(sys.argv[1]) if len(sys.argv) > 1 else 1
us = {}
for j in glob.glob(f'{D}/base/c{c}/*.json'):
    d = json.load(open(j))
    if d['rc'] or d['stopped']: sys.exit(j)
    for k, v in d['kernels'].items(): us[k.replace('vj_hy41_draft_', '')] = v['us']
us['append@3'] = 3.94; cnt = {}                      # simulator 3d90b9a1ce3b, MEASURED 3.9
for l in open(f'{D}/base/c{c}/list'):
    m = re.match(r'COUNT vj_hy41_draft_(\S+?)(?:c\d+s\d+)? (\d+)$', l)
    if m: cnt[m[1]] = cnt.get(m[1], 0)+int(m[2])
rec, tile = 4352, 197120; G = lambda k: int(k.split('@')[1])
def mb(k):
    n, g = k.split('@')[0], G(k)
    if n.startswith('q8'):
        r = {'q8w16_1': 96, 'q8w8_1': 16, 'q8w8_3v1024': 16, 'q8w8_3v2816': 44, 'q8w8_3v2560': 40, 'q8w8_3v3072': 48}[n]
        return g*r*rec/1e6                         # mlp_down has the same 48 records: kFfnShare = 3072
    return {'hs_rows3': g*tile, 'hs_bound': g*256*(256+12), 'q_r3': 2.1*2**20, 'value_r3': 2.8*2**20}.get(n, 0)/1e6
link = {'ar_cell@12': (0, 17.3)[1], 'ar_cell@1': 2.0, 'pick_cell@1': 2.0}     # MEASURED 22 for ar_cell@12 less the simulator's 4.75; the small ones one trip and polling
tot = [0]*5; print(f'card {c}: launch, times, MB read each, floor us, simulator us, link us, all of a kind with gap 0.88')
cnt['embed@12'] = cnt.get('embed@12', 0)+1; cnt['copy@1'] = 3; us['copy@1'] = 2.27
for k in sorted(cnt, key=lambda k: -cnt[k]*(us.get(k, 0)+link.get(k, 0)+.88)):
    if k not in us: print('MISSING', k); continue
    n = cnt[k]; b = mb(k); f = b*1e6/842e3; f /= 1; a = n*(us[k]+link.get(k, 0)+.88)
    for i, x in enumerate((n, n*b, n*f, n*us[k], n*link.get(k, 0))): tot[i] += x
    print(f'{k:18s} {n:3d} {b:8.2f} {f:7.1f} {us[k]:8.2f} {link.get(k, 0):6.1f} {a:8.1f}')
print(f'SUM launches {tot[0]} MB {tot[1]:.0f} floor {tot[2]:.0f} simulator {tot[3]:.0f} link {tot[4]:.0f} gaps {tot[0]*.8:.0f} to {tot[0]*.96:.0f} | total {tot[3]+tot[4]+tot[0]*.88:.0f}')
