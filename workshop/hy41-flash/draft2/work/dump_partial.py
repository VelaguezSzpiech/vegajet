#!/usr/bin/env python3
"""dump_partial.py IN.hyg OUTDIR   like hy41_draft_npy.py, but reads a file that ends early: keeps the complete positions only."""
import sys, os, struct, numpy as np
b = np.memmap(sys.argv[1], np.uint8, mode='r'); assert bytes(b[:4]) == b'HYG1'; o, out, DT = 4, {}, {0: np.float32, 1: np.int32, 2: np.float16}
while o + 8 <= len(b) and bytes(b[o:o+4]) == b'REC1':
    n = struct.unpack_from('<I', b, o+4)[0]; o += 8
    name = bytes(b[o:o+n]).decode(); o += n
    if o + 16 > len(b): break
    layer, pos, dt, nd = struct.unpack_from('<iiII', b, o); o += 16
    dims = struct.unpack_from(f'<{nd}Q', b, o); o += 8*nd; c = int(np.prod(dims)); s = c*DT[dt]().itemsize
    if o + s > len(b): break
    out[name, layer, pos] = np.frombuffer(b, DT[dt], c, o).reshape(dims[::-1]); o += s
names = {}
for k in out: names.setdefault(k[:2], []).append(k[2])
for k, v in sorted(names.items()): print(k, len(v), min(v), max(v), out[k[0], k[1], v[0]].shape, out[k[0], k[1], v[0]].dtype)
if sys.argv[2] != 'x':
    L = [25, 29, 33, 37, 41]; os.makedirs(sys.argv[2], exist_ok=True); n = 0
    while all((k, l, n) in out for l in L for k in ('kv_cmpr', 'k_pe')) and ('result_norm', -1, n) in out and ('argmax', -1, n) in out: n += 1
    tok = out['tokens', -1, -1].ravel(); am = np.array([out['argmax', -1, p].ravel()[0] for p in range(n)], np.int32)
    g = out[('greedy', -1, -1)].ravel() if ('greedy', -1, -1) in out else am[len(tok)-1:]           # greedy text: the next token is the argmax
    t = np.concatenate([tok, g])[:n].astype(np.int32)
    np.save(f'{sys.argv[2]}/tokens.npy', t); np.save(f'{sys.argv[2]}/argmax.npy', am); np.save(f'{sys.argv[2]}/head.npy', np.stack([out['result_norm', -1, p].ravel() for p in range(n)]))
    np.save(f'{sys.argv[2]}/kv_rows.npy', np.stack([np.stack([np.concatenate([out['kv_cmpr', l, p].ravel(), out['k_pe', l, p].ravel()]) for p in range(n)]) for l in L]))
    print(n, 'positions, prompt', len(tok))
