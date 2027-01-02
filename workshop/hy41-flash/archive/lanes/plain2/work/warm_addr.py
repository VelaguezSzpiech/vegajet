"""vj_hy41_warm in the published simulator: every buffer ends exactly where the weights end; one byte behind is an error. Then a buffer cut by 64 bytes must be refused, and the time of the fetch."""
import sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
c = isa.Code('/srv/dev-bulk/builds/hy41/plain2/l2test/vj_hy41_warm.hsaco')
REC = 4352
def run(name, segs, whole, cut=0, start=False):           # segs: (groups, q, rem, bytes)
    g = 0; w, end, q, rem, by, mem = [0]*4, [0]*4, [0]*4, [0]*4, [0]*4, []
    total = sum(s[0] for s in segs); lines = min([(3 << 20)//64//total]+[s[1]*s[3]//64 for s in segs])
    if whole: lines = min(s[1]*s[3]//64 for s in segs)
    for i, (n, a, r, b) in enumerate(segs):
        size = (n*a+r)*b; g += n; page = 0x100000000000+(i << 32); base = page if start else page+(-size % 4096)
        w[i], end[i], q[i], rem[i], by[i] = base, g, a, r, b; mem.append((base, np.zeros(size-(cut if i == len(segs)-1 else 0), np.uint8)))
    ka = struct.pack('<4Q', *w)+b''.join(struct.pack('<4I', *x) for x in (end, q, rem, by))+struct.pack('<II', lines, 0)
    try: r = card.launch(c, 'vj_hy41_warm', ka, (g*64, 1, 1), (64, 1, 1), mem, threads=4, dry=False)
    except Exception as e: return print(f'{name}: refused: {str(e)[:90]}') or 'refused'
    print(f"{name}: groups {g}, lines {lines}, {r['dram_b']/1e6:.2f} MB, {r['us']:.2f} us"); return 'ok'
K = {'in4': [(64, 1, 0, 12*REC), (36, 1, 0, 12*REC)], 'in4+index': [(64, 1, 0, 12*REC), (36, 1, 0, 12*REC), (8, 1, 0, 12*REC)],
     'first2': [(21, 8, 0, 6144), (65, 8, 0, 3264), (120, 4, 32, 6528)], 'ffn_out': [(240, 12, 192, 2176)]}
ok = all(run(n, s, wh, start=st) == 'ok' for n, s in K.items() for wh in (False, True) for st in (False, True))
bad = run('control: last segment 64 bytes short, everything read', K['in4'], True, 64)
print('PASS' if ok and bad == 'refused' else 'FAIL'); sys.exit(not (ok and bad == 'refused'))
