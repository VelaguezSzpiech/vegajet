"""ffn_out split over the cards (512 + 512 columns, 3.36 MB): time when its weights are in level 2 already. Private simulator copy, experiment, no forecast."""
import sys, struct, os
os.environ['HY_WARM_LO'], os.environ['HY_WARM_HI'] = '0x100000000000', '0x130000000000'
sys.path.insert(0, '/srv/dev-bulk/builds/hy41/plain2/sim')
import numpy as np, card, isa
new = isa.Code('/srv/dev-bulk/builds/hy41/plain2/up4/k.hsaco'); W, X, Y = 0x100000000000, 0x140000000000, 0x150000000000
for g in (240, 480, 768, 960):
    ka = struct.pack('<QQQIIIIII', W, X, Y, 3072, g, 3072//g, 3072 % g, 4 | 1 << 8, 0)+bytes(144)+struct.pack('<II', 1, 0x51385931)
    segs = [(W, np.zeros(3072*4*272, np.uint8)), (X, np.zeros(16384, np.uint8)), (Y, np.zeros(16384, np.uint8))]
    t = [card.launch(new, 'vj_hy41_q8_row1_nb4', ka, (g*64, 1, 1), (64, 1, 1), segs, par=dict(warm=w), threads=4) for w in (0, 1.7e6, 3.4e6)]
    print(f'groups {g:4d}: ' + '  '.join(f"{r['us']:.2f} us ({r['dram_b']/1e6:.2f} MB)" for r in t), flush=True)
