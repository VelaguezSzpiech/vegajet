#!/usr/bin/env python3
"""hy41_logits.py A.hyg B.hyg [C.hyg ...]: logits of A against each other file, position by position, while the input tokens are still the same.
Per position: relL2 and largest difference of the logits, A's best two tokens and their distance, the other file's best token.
A token that changes although distance > 2 * largest difference cannot come from these differences: exit 1."""
import struct, sys
import numpy as np
def read(path):
    logits, best = {}, {}
    with open(path, 'rb') as f:
        assert f.read(4) == b'HYG1', path
        while f.read(4) == b'REC1':
            name = f.read(struct.unpack('<I', f.read(4))[0]).decode()
            layer, pos, kind, nd = struct.unpack('<iiII', f.read(16))
            n = int(np.prod(struct.unpack(f'<{nd}Q', f.read(8 * nd))))
            v = np.frombuffer(f.read(4 * n), '<f4' if kind == 0 else '<i4')
            if name == 'logits': logits[pos] = v
            elif name == 'argmax': best[pos] = int(v[0])
    return logits, best
a, ba = read(sys.argv[1]); bad = 0
for path in sys.argv[2:]:
    b, bb = read(path); print(f'{path} against {sys.argv[1]}')
    for p in sorted(a):
        x, y = a[p].astype(np.float64), b[p].astype(np.float64)
        i = np.argpartition(x, -2)[-2:]; i = i[np.argsort(-x[i])]
        gap, d = x[i[0]] - x[i[1]], np.abs(x - y).max()
        print(f'  pos {p}: relL2 {np.linalg.norm(x - y) / np.linalg.norm(x):.3e}  max diff {d:.4f}  best {i[0]} then {i[1]}, distance {gap:.4f}  other best {int(y.argmax())}, its distance to {i[0]} {y.max() - y[i[0]]:.4f}')
        if ba[p] != int(x.argmax()) or bb[p] != int(y.argmax()): print('  recorded token is not the largest logit'); bad = 1
        if ba[p] != bb[p]:
            print(f'  -> tokens differ here ({ba[p]} / {bb[p]}); later positions have other inputs' ); bad |= gap > 2 * d; break
sys.exit(bad)
