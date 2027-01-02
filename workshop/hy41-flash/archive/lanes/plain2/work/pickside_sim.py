"""What would it save to run the shared gate/up product beside the choice instead of in split_first2? Published simulator, values not looked at (weights zero)."""
import sys, subprocess, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
B = '/srv/dev-bulk/builds/hy41/plain2'; M = '/srv/dev-bulk/builds/hy41/synth/real26/mod/'
g, _, h = subprocess.run([B+'/first2_ka'], capture_output=True, text=True, timeout=10).stdout.split(); ka = bytearray.fromhex(h)
seg = lambda a, n: (a, np.zeros(n, np.uint8))
segs = [seg(0x100000000000, 168*6144), seg(0x110000000000, 520*3264), seg(0x120000000000, 1024*3264), seg(0x140000000000, 0x80000), seg(0x150000000000, 1 << 20), seg(0x160000000000, 1 << 20)]
f = isa.Code(M+'vj_hy41_split_first2.hsaco')
def run(name, code, k, a, groups, wg): r = card.launch(code, k, bytes(a), (groups*wg, 1, 1), (wg, 1, 1), segs, threads=4); print(f"{name:44} {groups:4d} groups {r['us']:6.2f} us {r['dram_b']/1e6:.2f} MB", flush=True)
run('split_first2 today', f, 'vj_hy41_split_first2', ka, int(g), 192)
two = bytearray(ka); two[96:144] = bytes(48); two[192:196] = struct.pack('<I', 2)
run('without the shared product', f, 'vj_hy41_split_first2', two, 86, 192)
for f12 in ('dense12.hsaco',):
    c = isa.Code(M+f12)
    for n in (60, 120, 240):
        s = bytearray(ka[96:144]); s[28:40] = struct.pack('<III', n, 512//n, 512 % n)
        run('shared product alone', c, 'vj_hy41_q8_row1_nb12', bytes(s)+bytes(144)+struct.pack('<I', 1)+bytes(ka[196:200]), n, 192)
