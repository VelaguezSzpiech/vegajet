# lines.py TRACE   lines read per instruction: accesses, distinct lines (all groups), bytes
import sys, collections, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card
C = card.C
d = np.memmap(sys.argv[1], np.uint8); a = np.frombuffer(d[:64], np.uint64).astype(int)
sz = a[1]; ops = (card.Op*a[2]).from_buffer_copy(d[64:64+a[1]*a[2]].tobytes()); p = 64+a[1]*a[2]
S = collections.defaultdict(list)
for w in range(a[6]*a[3]):
    ne, nl = np.frombuffer(d[p:p+16], np.uint64).astype(int)
    ev = np.frombuffer(d[p+16:p+16+12*ne], np.uint32).reshape(-1, 3); ln = np.frombuffer(d[p+16+12*ne:p+16+12*ne+8*nl], np.uint64); p += 16+12*ne+8*nl
    for op, at, n in ev:
        if n >> 31 or ops[op].unit not in (3, 4, 5): continue
        n &= ~(1 << 30); S[op].append(ln[at+1:at+1+n].copy())
allr = []
for op, x in sorted(S.items()):
    y = np.concatenate(x); u = np.unique(y); allr.append(u); print(f'{ops[op].pc:6x} unit {ops[op].unit} B{ops[op].nbytes:2} runs {len(x):6} lines {len(y):7} = {len(y)*64/1e6:6.2f} MB distinct {len(u)*64/1e6:6.2f} MB')
u = np.unique(np.concatenate(allr)); print('distinct lines over all', len(u)*64/1e6, 'MB')
