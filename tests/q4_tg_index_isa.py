#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay the three real gfx906 launches, including all 640 rows. Times are simulations, not GPU benchmarks."""
import argparse
import os
from pathlib import Path
import struct
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', help='vj_q4_kquant.co')
    p.add_argument('fused', help='vj_q4_tg_index.co')
    p.add_argument('--irongate', type=Path, default=Path(__file__).resolve().parents[1] / 'tools' / 'irongate')
    args = p.parse_args()
    os.environ.setdefault('SIM_NOPAUSE', '1')
    sys.path.insert(0, str(args.irongate))
    import card
    import isa
    split, fused = isa.Code(args.split), isa.Code(args.fused)
    rng = np.random.default_rng(216953)
    cols, qs, ks = 2048, 512, 128
    weights = rng.integers(-15, 16, (qs + ks, cols), dtype=np.int16).astype(np.float32)
    q, k = (weights.view('<u4') >> 16).astype('<u2')[:qs], (weights.view('<u4') >> 16).astype('<u2')[qs:]
    act = rng.integers(-15, 16, cols, dtype=np.int16).astype('<f4')
    # All products and sums are exact in FP32, even under a different reduction order.
    oracle = (weights.astype(np.int64) @ act.astype(np.int64)).astype('<f4')
    split_y, fused_y = (np.full(qs+ks+2, -4.25, dtype='<f4') for _ in range(2))
    def launch(co, sym, ka, ng, segs):
        r = card.launch(co, sym, ka, (ng*256, 1, 1), (256, 1, 1),
                        [(va, ary.reshape(-1).view('u1')) for va, ary in segs], dry=False, threads=2)
        if any(card.soft.last):
            raise RuntimeError(f'{sym}: invalid memory accesses {card.soft.last}')
        return r['us']
    qva, kva, xva, yva = (0x10000000000*i for i in range(1, 5))
    base_time = 0.
    for va, w, dest, n in [(qva,q,4,qs), (kva,k,4+qs*4,ks)]:
        ka = struct.pack('<7Q8I', va,0,0,xva,0,0,yva+dest,n,cols,1,cols,qs+ks,0,1,0)
        base_time += launch(split,'vj_q4_gemv_bf16',ka,n//4,[(va,w),(xva,act),(yva,split_y)])
    ka = struct.pack('<4Q4I', qva,kva,xva,yva+4,1,0,1,0)
    fused_time = launch(fused,'vj_q4_tg_index_m1',ka,(qs+ks)//4,[(qva,q),(kva,k),(xva,act),(yva,fused_y)])
    for y in (split_y, fused_y):
        if (y[[0,-1]] != -4.25).any() or not np.array_equal(y[1:-1],oracle):
            raise RuntimeError(f'wrong outputs: {np.count_nonzero(y[1:-1] != oracle)} / {qs+ks}, canaries: {y[[0,-1]]}')
    print(f'PASS: both binary paths matched 640 independently computed outputs; 0 out-of-bounds accesses.\n'
          f'IronGate {card.version()}, SIMULATED single rank: split sum {base_time:.3f} us, fused {fused_time:.3f} us. '
          'Split sum assumes isolated launches, not queue overlap; not measured speed.')


if __name__ == '__main__':
    main()
