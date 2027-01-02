"""hist.py TRACE: what each memory instruction of a stored launch moves (per CU)."""
import collections, struct, sys
import numpy as np
import card
d = np.memmap(sys.argv[1], np.uint8)
a = np.frombuffer(d[:64], np.uint64).astype(int)
ops = (card.Op*a[2]).from_buffer_copy(d[64:64+a[1]*a[2]].tobytes())
p = 64+a[1]*a[2]
h = collections.defaultdict(lambda: np.zeros(4))
for w in range(a[6]*a[3]):
    ne, nl = np.frombuffer(d[p:p+16], np.uint64).astype(int)
    ev = np.frombuffer(d[p+16:p+16+12*ne], np.uint32).reshape(-1, 3)
    ln = np.frombuffer(d[p+16+12*ne:p+16+12*ne+8*nl], np.uint64)
    p += 16+12*ne+8*nl
    if w % 7:
        continue
    for op, at, n in ev:
        if n >> 31:                                  # a row of plain instructions
            continue
        n &= ~(1 << 30)
        o = ops[op]
        if o.unit in (2, 3, 4, 5, 6):
            x = h[op]
            x += (1, ln[at] if o.unit in (3, 4, 5) else 0, n if o.unit != 2 else at/10, 0)
for op, x in sorted(h.items()):
    o = ops[op]
    c = x[0]*7/60
    print(f'{o.pc:6x} unit {o.unit} bytes {o.nbytes:2} two {o.two} runs/CU {c:7.0f} lanes {x[1]/x[0]:5.1f} lines-or-cycles {x[2]/x[0]:5.2f}  total/CU {x[2]/x[0]*c:8.0f}')
