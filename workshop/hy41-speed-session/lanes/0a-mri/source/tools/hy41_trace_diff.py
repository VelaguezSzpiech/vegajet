#!/usr/bin/env python3
"""hy41_trace_diff.py A.trc B.trc [CONTROL.trc]: two arms step by step on the same input tokens (hy41_engine, case field trace).
Per step: relL2 of attn_in and ffn_in of every layer (card 0 after each site), experts that differ, relL2 of the logits.
CONTROL is A with one flipped input bit: what pure amplified rounding looks like. Reports the first step and layer above the limits."""
import struct, sys
import numpy as np
NAME = {ord('a'): 'attn_in', ord('f'): 'ffn_in', ord('e'): 'experts', ord('l'): 'logits'}
def steps(path):
    with open(path, 'rb') as f:
        while (h := f.read(16)):
            magic, tok, best, n = struct.unpack('<4I', h); assert magic == 0x31435254, path
            t = f.read(16 * n)
            if len(t) < 16 * n: return
            q = np.frombuffer(t, '<i4').reshape(n, 4); out, lg = {}, []
            raw = f.read(4 * int(q[:, 3].sum()))
            if len(raw) < 4 * int(q[:, 3].sum()): print(f'  {path}: ends inside a step, that step is left out'); return
            v = np.frombuffer(raw, '<f4'); at = 0
            for k, layer, kind, words in q:
                x = v[at:at + words]; at += words
                if NAME[k] == 'logits': lg.append(x)
                else: out[NAME[k], int(layer)] = np.sort(x.view('<i4')) if kind else x
            out['logits', 99] = np.concatenate(lg); yield tok, best, out
def rel(x, y):
    x, y = x.astype('f8'), y.astype('f8'); return float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-300))
def compare(pa, pb, label):
    rows, first, flips0 = [], {}, None
    for s, ((ta, ba, a), (tb, bb, b)) in enumerate(zip(steps(pa), steps(pb))):
        if ta != tb: print(f'  input tokens differ from step {s} on'); break
        assert a.keys() == b.keys()
        order = sorted((k for k in a if k[0] in ('attn_in', 'ffn_in')), key=lambda k: (k[1], k[0]))
        d = {k: rel(a[k], b[k]) for k in order}
        fl = {k[1]: len(np.setdiff1d(a[k], b[k])) for k in a if k[0] == 'experts'}
        for lim in (0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            if lim not in first:
                hit = next((k for k in order if d[k] > lim), None)
                if hit: first[lim] = (s, hit, d[hit])
        if flips0 is None and any(fl.values()):
            l = min(k for k, v in fl.items() if v); flips0 = (s, l, fl[l], d.get(('ffn_in', l)))
        lg = a['logits', 99]; top = np.partition(lg, -2)[-2:]
        rows.append((s, d.get(('ffn_in', 0), 0), max(d.values()), sum(fl.values()), rel(lg, b['logits', 99]), float(top[1] - top[0]), float(np.abs(lg - b['logits', 99]).max()), ba != bb))
    r = np.array(rows, float); print(f'{label}: {len(r)} steps')
    for lim, (s, k, v) in first.items(): print(f'  first above {lim:g}: step {s} layer {k[1]} {k[0]} relL2 {v:.3e}')
    print('  first other expert:', 'none' if flips0 is None else 'step %d layer %d, %d of 16 differ, relL2 of that ffn_in %.3e' % flips0)
    for lo, hi in ((0, 16), (16, 64), (64, 256), (256, 600), (600, 1000), (1000, 1212)):
        q = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
        if len(q): print(f'  steps {lo:4}-{lo+len(q)-1:4}: logits relL2 median {np.median(q[:,4]):.2e} max {q[:,4].max():.2e}; worst layer median {np.median(q[:,2]):.2e}; other experts per step {q[:,3].mean():.2f} of 656')
    t = r[r[:, 7] > 0]; print(f'  steps with another best token: {len(t)}' + ''.join(f'\n    step {int(x[0])}: distance of the best two {x[5]:.4f}, largest logit difference {x[6]:.4f}' for x in t[:20]))
    return r
a = compare(sys.argv[1], sys.argv[2], 'B against A')
if len(sys.argv) > 3:
    c = compare(sys.argv[1], sys.argv[3], 'control (one bit) against A'); n = min(len(a), len(c))
    print(f'logits, B difference / control difference: geometric mean {np.exp(np.mean(np.log(np.maximum(a[:n,4],1e-12)/np.maximum(c[:n,4],1e-12)))):.2f}, B larger in {int((a[:n,4]>c[:n,4]).sum())} of {n} steps')
