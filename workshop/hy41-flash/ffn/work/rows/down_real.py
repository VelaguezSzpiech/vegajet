#!/usr/bin/env python3
"""down_real.py LAYER TEXT OUT.bin   Card 0's share (columns 0..511) of the expert down matrices of four neighbouring rows, with their recorded routes.
The four rows are the ones whose number of distinct experts is the median of the text. ggml blocks: u8[D][1536][2][block]. File form: as real.py."""
import sys, struct, numpy as np
sys.dont_write_bytecode = True; sys.path[:0] = ['/srv/dev/projects/hy41-flash/math/work']
import gg
l, text = int(sys.argv[1]), sys.argv[2]; bb = {'IQ4_XS': 136, 'IQ3_S': 110, 'IQ3_XXS': 98}
a = np.array([x for x in (s.split() for s in open(f'/srv/dev-bulk/builds/hy41/ref/golden/exact/{text}.experts.tsv').readlines()[1:]) if len(x) == 19], int)
m = a[a[:, 0] == l]; m = m[np.unique(m[:, 1], return_index=True)[1]]; p = m[:, 1]
w = [(len(np.unique(m[i:i + 4, 3:])), i) for i in range(len(p) - 3) if p[i] >= 30 and p[i + 3] == p[i] + 3]
w.sort(); D, i = w[len(w) // 2]; ids = m[i:i + 4, 3:].astype(np.uint32); u = np.unique(ids).astype(np.uint32)
shape, fmt, off, size = gg.T[f'blk.{l}.ffn_down_exps.weight']; b = bb[fmt]; per = size // 512; assert per == 1536 * 6 * b
raw = b''.join(np.frombuffer(gg.read(off + int(e) * per, per), np.uint8).reshape(1536, 6, b)[:, :2].tobytes() for e in u)
print(f'layer {l} {fmt} {text} positions {p[i]}..{p[i]+3}: {D} distinct experts, bytes {len(raw)}')
with open(sys.argv[3], 'wb') as f:
    d = {'ids': ids.tobytes(), 'experts': u.tobytes(), 'raw': raw}
    f.write(struct.pack('<4sIII', b'ROWS', l, int(b), len(d)))
    for k, v in d.items(): f.write(struct.pack('<16sQ', k.encode(), len(v)))
    for v in d.values(): f.write(v)
