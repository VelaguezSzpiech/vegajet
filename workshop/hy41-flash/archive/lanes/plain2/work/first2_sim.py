#!/usr/bin/env python3
"""vj_hy41_split_first2 when level 2 already holds the first N bytes of what the waves read. Experiment in the private simulator copy, no forecast. Weights are zero, addresses real in shape."""
import sys, subprocess
B='/srv/dev-bulk/builds/hy41/plain2'; sys.path.insert(0, B+'/sim')
import numpy as np, card, isa
g, _, ka = subprocess.run([B+'/first2_ka'], capture_output=True, text=True, timeout=10).stdout.split()
c = isa.Code('/srv/dev-bulk/builds/hy41/synth/real24/mod/vj_hy41_split_first2.hsaco')
def seg(a, n): return (a, np.zeros(n, np.uint8))
segs = [seg(0x100000000000, 168*6144), seg(0x110000000000, 520*3264), seg(0x120000000000, 1024*3264), seg(0x140000000000, 0x80000), seg(0x150000000000, 1<<20), seg(0x160000000000, 1<<20)]
for w in (0, 1e6, 2e6, 3e6, 3.8e6, 8e6):
    par = dict(warm=w); 
    if w == 8e6: par['l2_bytes'] = 1<<24       # all of it, impossible on the card: the limit
    r = card.launch(c, 'vj_hy41_split_first2', bytes.fromhex(ka), (int(g)*192,1,1), (192,1,1), segs, par=par, threads=4)
    print(f"warm {w/1e6:3.1f} MB  {r['us']:6.2f} us  from memory {r['dram_b']/1e6:5.2f} MB", {k: round(v,2) for k,v in r.items() if k in ('start_us','at_once','stall_mem','stall_lds')}, flush=True)
