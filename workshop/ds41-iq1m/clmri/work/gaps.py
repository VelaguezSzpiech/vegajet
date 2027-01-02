#!/usr/bin/env python3
"""gaps.py JSON...   block table for GAPS.md from vj_mri_timeline.py --json dumps.
Floor = bytes that have to be read, split evenly over three cards at 841.6 GB/s each (RIG_POLICY, MEASURED).
Bytes are from the GGUF headers (work/ggufbytes.py, MB per step, one token)."""
import json, sys, collections

BW = 841.6e3  # bytes per us per card
MB = 1e6
DENSE5 = 80.7 + 24.3            # MB/layer: q_b, o_a, o_b + shared expert gate/up/down
BLOCKS = [  # key, title, floor us one row, floor us six rows, lead
    ('dense', 'dense Q5_K: q_b, o_a, o_b, shared expert', DENSE5 * 40, DENSE5 * 40, 'clkern (lane attn)'),
    ('routed', 'routed experts gate/up/down', 6 * 6.36 * 40, 22 * 6.36 * 40, 'clkern (lanes experts, xdown)'),
    ('qakv', 'q_a + kv (Q8_0)', 389.9, 389.9, 'clkern (lane attn)'),
    ('head', 'output head', 455.1, 455.1, 'clkern (lane dshead)'),
    ('bf16', 'router + compressor/indexer BF16', 281.0, 281.0, 'clkern (lane flow)'),
    ('hcpost', 'HC, post, prepare, compress, engram', 157.0, 157.0, 'clstep (lane flow)'),
    ('csa', 'CSA + union (window/KV bytes not modelled)', 0, 0, 'clkern (lane csa)'),
    ('index', 'sparse index', 0, 0, 'lane csa'),
    ('copy', 'copies and publish (PCIe not modelled)', 0, 0, 'clstep'),
    ('other', 'other', 0, 0, 'clmri'),
]


def klass(n, rows):
    if n.endswith('@head'):
        return 'head'
    if 'memcpy' in n or 'gtt_pub' in n or 'p2p_pub' in n:
        return 'copy'
    if 'csa' in n:
        return 'csa'
    if 'idx' in n or 'index' in n or 'ikey_m' in n and 'compress' not in n or 'radix' in n or 'select' in n or 'score' in n:
        return 'index'
    if 'iq1m_gu' in n or 'iq1m_down' in n:
        return 'routed'
    if 'q8_0' in n:
        return 'qakv'
    if 'q5k' in n:
        return 'dense'
    if 'bf16' in n:
        return 'bf16'
    if any(k in n for k in ('hc_', 'post', 'prepare', 'compress', 'engram', 'cvt')):
        return 'hcpost'
    if 'argmax' in n or 'head' in n:
        return 'head'
    return 'other'


for path in sys.argv[1:]:
    for key, d in json.load(open(path)).items():
        rows = int(key.split('_')[0][1:])
        step = d['step_us']
        crit = collections.Counter()
        for k, v in d['path'].items():
            a = k.split('/')
            if a[0] == 'name':
                crit[klass(a[1], rows)] += v
        card = [collections.Counter() for _ in range(3)]
        for r, c in enumerate(d['cards']):
            for n, v in c['per'].items():
                if 'p2p_wait' not in n:
                    card[r][klass(n, rows)] += v
        gaps = {k.split('/')[1]: v for k, v in d['path'].items() if k.startswith('gap/')}
        print('\n### %s: traced step %.0f us' % (key.replace('m', 'rows ').replace('_p', ', position '), step))
        print('| block | on critical path us | share | floor us | gap us | card 0/1/2 busy us | lead |')
        print('|---|---:|---:|---:|---:|---|---|')
        table = []
        for b, title, f1, f6, lead in BLOCKS:
            fl = (f1 if rows == 1 else f6) * MB / 3 / BW
            busy = '/'.join('%.0f' % card[r][b] for r in range(3))
            if crit[b] or card[0][b]:
                table.append((title, crit[b], fl, crit[b] - fl, busy, lead))
        for kind, title in (('gap-launch', 'idle: doorbell rung, card not started yet'),
                            ('gap-host', 'idle: host had not rung the doorbell'),
                            ('head-gap', 'idle: step start before first kernel'),
                            ('tail', 'idle: after last kernel (host head/return)')):
            table.append((title, gaps.get(kind, 0), 0, gaps.get(kind, 0), '', 'clstep'))
        for t, m, fl, gap, busy, lead in sorted(table, key=lambda x: -x[3]):
            print('| %s | %.0f | %.1f%% | %.0f | %.0f | %s | %s |' % (t, m, 100 * m / step, fl, gap, busy, lead))
        s = sum(x[1] for x in table)
        fs = sum(x[2] for x in table)
        print('| unexplained (medians of the parts do not add exactly) | %.0f | %.1f%% | | | | |' % (step - s, 100 * (step - s) / step))
        print('| **sum** | **%.0f** | 100%% | **%.0f** | **%.0f** | | |' % (step, fs, step - fs))
        conc = d.get('conc', {})
        print('\nCards computing at once, us: ' + ', '.join('%s %.0f' % (
            'none' if k[0] == '0' else 'only card %s' % k.split('_')[1] if k[0] == '1' else 'two' if k[0] == '2' else 'all three', v)
            for k, v in sorted(conc.items())))
        print('Launches on the critical path: %.0f' % d['path_launches'])
