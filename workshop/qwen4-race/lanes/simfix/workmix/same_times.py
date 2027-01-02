import json, os, struct, sys
import numpy as np
sim = os.path.abspath(sys.argv[1])
sys.path.insert(0, sim)
os.environ['SIM_NOPAUSE'] = '1'
import card, isa
H = os.path.abspath('new/tests')
A, B, O = 0x100000000000, 0x100000100000, 0x100000200000
out = {}
a = np.arange(64, dtype=np.uint32) + 1
b = np.arange(64, dtype=np.uint32) * 3 + 2
o = np.zeros(64 * 64, np.uint32)
code = isa.Code(H + '/values.hsaco')
for name, args, grid, block, mem in [
    ('flags', struct.pack('<QQQ', A, B, O), (1 * 64, 1, 1), (64, 1, 1), [(A, a.copy().view(np.uint8)), (B, b.copy().view(np.uint8)), (O, o.copy().view(np.uint8))]),
    ('rtn', struct.pack('<QQQ', A, B, O), (1 * 64, 1, 1), (64, 1, 1), [(A, a.copy().view(np.uint8)), (B, b.copy().view(np.uint8)), (O, o.copy().view(np.uint8))]),
]:
    r = card.launch(code, name, args, grid, block, mem, dry=False, threads=1)
    out[name] = r['us']
for n in (1, 5, 240):
    c = np.zeros(256, np.uint32)
    oo = np.zeros(128 * n, np.uint32)
    r = card.launch(code, 'meet', struct.pack('<QQI', A, O, n), (n * 128, 1, 1), (128, 1, 1),
                    [(A, c.view(np.uint8)), (O, oo.view(np.uint8))], dry=False, threads=1)
    out[f'meet{n}'] = r['us']
print(json.dumps(out, sort_keys=True))
