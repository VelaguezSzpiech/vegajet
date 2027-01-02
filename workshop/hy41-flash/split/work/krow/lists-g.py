#!/usr/bin/env python3
# lists-g.py DIR   code lists of @k4 with @trips2 (without @core2) out of DIR/pack-krow16.txt: pack-krow-sp.txt (same targets as today, SPREAD where a site follows), pack-krow-attn.txt (SPREAD also in the attention launches; tails of expert launches bring nothing, next1 MEASURED)
import glob, subprocess, sys
D = sys.argv[1]; size = {}
for f in glob.glob(D+'/mod/*.hsaco'):
    for l in subprocess.run(['readelf', '-sW', f], capture_output=True, text=True).stdout.splitlines():
        p = l.split()
        if len(p) == 8 and p[3] == 'FUNC': size[p[7]] = int(p[2], 0)
H = 'vj_hy41_'; ren = {'split_last': 'split_last_t', 'lin_qk': 'lin_qk_t', 'q8_row1_nb8': 'q8_row1_nb8_t'}
rows = [l.split() for l in open(D+'/pack-krow16.txt')]
n = lambda x: x if x == 'self' else ren.get(x[8:], x[8:])
blocks = lambda t: sum((size[H+x]+4095)//4096 for x in t)
wide = {}
for k in '432':
    wide |= {f'rmi_in4_k{k}': [f'rmq_k{k}'], f'rmq_k{k}': [f'rmc_win_k{k}'] + (['rmk_core_k2'] if k == '2' else []), f'rmc_win_k{k}': [f'rmi_val_k{k}', f'rows_q8s16_k{k}'], f'rmi_val_k{k}': [f'rows_q8s16_k{k}', f'rows_q8s8_k{k}'],
             f'rows_lane8_k{k}': ['site4_rows64_relay', 'rkt_close', f'rmi_in4_k{k}'] + ([f'rmq_k{k}'] if k != '4' else [])}
wide |= {'rmc_sp_k4': ['rmi_val_k4', 'rows_q8s8_k4'], 'rmc_sp_k3': ['rmi_val_k3', 'rows_q8s8_k3'], 'rmk_core_k2': ['rmi_val_k2', 'rows_q8s8_k2']}
wide |= {'lin_in16': ['lin_qk_t'], 'lin_qk_t': ['lin_query'], 'lin_query': ['q8s_val_t'], 'q8_row1_nb8_t': ['site4_rows64', 'close_t', 'lin_in16']}      # as in nx-attn.txt of the plain step
sp, wd = [], []
for word, k, w, nx in rows:
    k = n(k); t = [n(x) for x in nx.split(',')] if nx not in ('-',) else []
    def line(t, spread):
        ok = spread and int(w) >= 240 and 'self' not in t and 1 <= blocks(t) <= 8
        return f"{'SPREAD' if ok else 'PACK'} {H+k} {w} {','.join(x if x == 'self' else H+x for x in t) or '-'}"
    site = any('site' in x or 'split_pick' in x for x in t)
    sp.append(line(t, site))
    u = wide.get(k, t); wd.append(line(u, site or k in wide))
    if k in wide: print(k, w, 'waves', blocks(u), 'blocks', wd[-1].split()[0], ','.join(u))
for f, x in (('sp', sp), ('attn', wd)): open(f'{D}/pack-krow-{f}.txt', 'w').write('\n'.join(x)+'\n')
