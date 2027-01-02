"""scalar_rate.py: scalar lines (64 bytes) per cycle that the CARD delivered in every measured case, from the stored traces and the measured time. Needs no constant of the time model."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card, cases
O = card.C.sizeof(card.Op)
def count(f):
    b = np.memmap(f, np.uint8, 'r'); h = b[:64].view(np.uint64); no, groups, nw = int(h[2]), int(h[6]), int(h[3]); at = 64
    ops = np.frombuffer(b[at:at+no*O].tobytes(), np.dtype([('w', np.int32, O//4)])); unit, nb = ops['w'][:, 5], ops['w'][:, 6]; at += no*O
    n = lines = by = valu = 0; seen = 0
    while at < len(b):
        ne, nl = (int(x) for x in np.frombuffer(b[at:at+16].tobytes(), np.uint64)); at += 16
        e = np.frombuffer(b[at:at+12*ne].tobytes(), np.uint32).reshape(-1, 3); at += 12*ne+8*nl; seen += 1
        row = e[:, 2] >> 31 == 1; z = e[~row]; m = unit[z[:, 0]] == 6
        n += m.sum(); lines += (z[m, 2] & 0x3fffffff).sum(); by += nb[z[m, 0]].sum()
    return int(n), int(lines), int(by), seen
if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1].endswith('.trc'):      # scalar_rate.py TRACE.trc MICROSECONDS (without launch cost)
        x = count(sys.argv[1]); print('%.2f lines/cycle, %d reads, %d lines, %d waves' % (x[1]/(float(sys.argv[2])*1725), x[0], x[1], x[3])); sys.exit()
    R = []
    for c in cases.load():
        if c[1] == 'op' or sum(map(os.path.getsize, c[4])) > float(os.environ.get("CAP", 4e7)): continue
        try: x = np.sum([count(f) for f in c[4]], 0)
        except Exception as z: print(c[0], type(z).__name__, z); continue
        us = c[2]-c[3]-1.3*len(c[4]); R.append((x[1]/(us*1725), x[2]/64/(us*1725), c[0], c[1], c[2], x[0], x[3]))
    for r in sorted(R, reverse=True)[:int(sys.argv[1]) if len(sys.argv) > 1 else 25]: print('%5.2f lines/cycle  %5.2f x 64 B/cycle  %-42s %-24s card %7.2f us  %d reads, %d waves' % r)
