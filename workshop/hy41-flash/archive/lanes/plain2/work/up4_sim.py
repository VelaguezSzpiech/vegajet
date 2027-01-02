import sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
new, old = isa.Code('/srv/dev-bulk/builds/hy41/plain2/up4/k.hsaco'), isa.Code('/srv/dev-bulk/builds/hy41/synth/real24/mod/out.hsaco')
W, X, Y = 0x100000000000, 0x140000000000, 0x150000000000
def run(c, k, nb, g):
    s = struct.pack('<QQQIIIIII', W, X, Y, 3072, g, 3072//g, 3072 % g, nb | 1 << 8, 0)
    ka = s+bytes(144)+struct.pack('<II', 1, ABI)
    segs = [(W, np.zeros(3072*nb*272, np.uint8)), (X, np.zeros(16384, np.uint8)), (Y, np.zeros(16384, np.uint8))]
    r = card.launch(c, k, ka, (g*nb*16, 1, 1), (nb*16, 1, 1), segs, threads=4)
    print(f"nb {nb} groups {g:4d}: {r['us']:6.2f} us, {r['dram_b']/1e6:.2f} MB, first instruction {r['start_us']:.2f}", flush=True)
ABI = int(sys.argv[1], 0) if len(sys.argv) > 1 else 0x51385931
for g in (240,): run(old, 'vj_hy41_q8_row1_nb8', 8, g)
for g in (240, 384, 480, 768, 1024): run(new, 'vj_hy41_q8_row1_nb4', 4, g)
