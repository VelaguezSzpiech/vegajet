#!/usr/bin/env python3
"""catalogs/KERNEL_OBS.json: one-card kernel timings of all our models, one row per (model, class, format, shape, rows), fastest exact variant.
Sources: COST lines in card logs (Hy4.1, format in fit_cost.py there), COST_OBS.json (Qwen4, DeepSeek experts), DeepSeek dense probes below.
Any project adds data by printing in a card log:  COST class=q8_dense format=Q5_K weights=N bytes=N acts=N rows=1 launches=1 us=X name=text"""
import glob, json, re
from pathlib import Path
P = Path('/srv/dev/projects'); OUT = Path(__file__).resolve().parents[1]/'catalogs/KERNEL_OBS.json'
FMT = {'8': 'Q8_0', 'Q8': 'Q8_0', '13': 'Q5_K', '16': 'IQ2_XXS', '18': 'IQ3_XXS', '19': 'IQ1_S', '21': 'IQ3_S', '22': 'IQ2_S', '23': 'IQ4_XS', '30': 'BF16'}
best = {}


def add(model, cls, fmt, weights, nbytes, acts, rows, launches, us, source, arith='fp32'):
    fmt = FMT.get(fmt, fmt)
    k = model, cls, fmt, weights, rows     # not the bytes: the fastest pack of the same weights counts
    if us > 0 and weights > 0 and (k not in best or us < best[k]['us']):
        best[k] = dict(model=model, cls=cls, format=fmt, weights=weights, bytes=nbytes, acts=acts, rows=rows, launches=launches, us=us, arith=arith, source=source)


for o in json.loads((P/'hy41-flash/gate/math_engine/catalogs/COST_OBS.json').read_text()):
    add('qwen4' if 'qwen4' in o['source'] else 'ds41', o['cls'], o['format'], o['weights'], o['bytes'], o.get('acts') or round(2*o['weights']**.5), o['rows'], o['launches'], o['us'], o['source'], 'int8' if 'qwen4' in o['source'] else 'fp32')
for model, pat in (('hy41', 'hy41-flash/*/work/cards/*.log'), ('ds41', 'ds41-iq1m/*/work/cards/*.log')):
    for f in sorted(glob.glob(str(P/pat))):
        for m in re.finditer(r'^COST (class=\S+ format=\S+ weights=\d+ .*us=[\d.]+.*)$', Path(f).read_text(errors='replace'), re.M):
            d = dict(x.split('=', 1) for x in m[1].split() if '=' in x)
            if re.search(r'(^|_)d?ro\d*$|read.?only', d.get('name', '')):
                continue        # reads the weights and computes nothing: a floor, no kernel
            try:
                if d['class'] in ('q8_dense', 'iq_expert') and int(d.get('launches', 1)) == 1:
                    w = int(d['weights'])
                    add(model, d['class'], d['format'], w, int(d['bytes']), int(d['acts']) if 'acts' in d else round(2*w**.5), int(d.get('rows', 1)), 1, float(d['us']), f)
            except (KeyError, ValueError):
                pass
# DeepSeek dense: shapes from dsmoe/work/probe_pipe2_diag.cpp, one row from pipe2b.log, six rows from spec6-1.log (base arm)
for name, fmt, r, c, n, one, six in (('oa', 'Q5_K', 3*1024, 4096, 1, 17.616, 46.12), ('ob', 'Q5_K', 5120, 3072, 1, 20.504, 50.24), ('sd', 'Q5_K', 5120, 768, 1, 7.864, 19.06),
                                    ('gu', 'Q5_K', 768, 5120, 2, 14.264, 35.50), ('qakv', 'Q8_0', 1792, 5120, 1, 15.960, 36.92)):
    w = r*c*n
    for rows, us, src in ((1, one, 'ds41-iq1m/dsmoe/work/cards/pipe2b.log'), (6, six, 'ds41-iq1m/dsdense/work/cards/spec6-1.log')):
        add('ds41', 'q8_dense', fmt, w, round(w*(.6875 if fmt == 'Q5_K' else 1.0625)), r*n+c, rows, 1, us, src)
# Finished engines, from the profile of the whole model (rank 0): Qwen4 fused/work/quick_pi61/steps.log (int8 dot products), Nano batch/work/prof.log. Weights per card.
S, third = 'qwen4-race/fused/work/quick_pi61/steps.log', lambda r, c, n=1: round(r*c*n/3)
for fmt, w, times in (('Q8_0', third(2048, 12288), {1: 394.6/30, 4: 482.8/30, 32: 2442.3/30}), ('Q8_0', third(4096, 2048), {1: 281.8/40, 4: 426.5/40, 32: 1522.8/40}),
                      ('Q8_0', third(2048, 9216), {1: 118.6/10, 4: 147/10, 32: 728.9/10}), ('Q6_K', third(2048, 248320), {1: 239.0, 4: 305.8}),
                      ('Q4_K', third(2048, 512, 16), {1: 223.6/24}), ('Q5_K', third(2048, 512, 16), {1: 168.5/16})):
    for rows, us in times.items():
        add('qwen4_final', 'q8_dense', fmt, w, round(w*{'Q8_0': 34/32, 'Q6_K': 210/256, 'Q5_K': 176/256, 'Q4_K': 144/256}[fmt]), round(2*w**.5), rows, 1, round(us, 3), S, 'int8')
add('nano', 'q8_dense', 'Q8_0', third(3072, 262144), round(third(3072, 262144)*34/32), 88405, 1, 1, 337.08, '/srv/dev-bulk/builds/m5n/batch/work/prof.log', 'int8')
OUT.write_text(json.dumps(sorted(best.values(), key=lambda o: (o['cls'], o['model'], o['format'], o['rows'], o['weights'])), indent=0)+'\n')
print(len(best), 'kernels in', OUT)
