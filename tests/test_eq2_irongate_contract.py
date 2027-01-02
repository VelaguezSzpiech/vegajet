#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""After building eq2_irongate_contract.hip, validate the simulator predicate and HIP shim on CPU."""
import argparse
import os
from pathlib import Path
import struct
import sys
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('object')
    parser.add_argument('--objdump')
    args = parser.parse_args()
    if args.objdump:
        os.environ['IRONGATE_OBJDUMP'] = args.objdump
    os.environ.setdefault('SIM_NOPAUSE', '1')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'irongate'))
    import isa
    import card
    if args.objdump and hasattr(isa, 'OBJDUMP'):
        isa.OBJDUMP = args.objdump
    # In class-bit order: signaling NaN, quiet NaN, -infinity, -normal,
    # -subnormal, -0, +0, +subnormal, +normal, +infinity. Both NaN signs.
    patterns = np.array([0x7c01, 0x7e02, 0xfc00, 0xbc00, 0x8001, 0x8000,
                         0x0000, 0x0001, 0x3c00, 0x7c00, 0xfc01, 0xfe02], dtype=np.uint32)
    n = 2*3*2*64
    i = np.arange(n, dtype=np.uint32)
    j = i % len(patterns)
    mask = 1 << (i // len(patterns) % 10)
    mask[(i//(10*len(patterns))) % 3 == 1] = 0x3ff
    mask[(i//(10*len(patterns))) % 3 == 2] = 0
    values = patterns[j] | (np.uint32(0xdeed) << 16)
    gold = ((i//64) << 16) | ((i % 64) << 1) | ((mask >> (j % 10)) & 1)
    out = np.full(n, 0xffffffff, np.uint32)
    addr = [0x100000000000 + (k << 24) for k in range(3)]
    m = [(va, x.view('u1')) for va,x in zip(addr, (values, mask, out))]
    card.launch(isa.Code(args.object), 'eq2_contract', struct.pack('<3Q', *addr),
                (16, 12, 4), (8, 4, 2), m, dry=False, threads=2)
    if not np.array_equal(gold, out) or any(card.soft.last):
        raise SystemExit('FAIL incorrect launch-index/class predicates or buffer bounds')
    print(f'PASS {n} real-code-object lane/group/predicate results (simulated)')

if __name__ == '__main__':
    main()
