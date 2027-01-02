# SPDX-License-Identifier: AGPL-3.0-only
"""Replay real stock and long gfx906 scan code objects with identical logical inputs.

This measures neither host/BAR0 traffic nor swarm speed. It forecasts the transmitting
workgroup and verifies all selected IDs and both full-width tags on two destinations.
"""
import argparse
from pathlib import Path
import struct
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--long", type=Path, required=True)
    parser.add_argument("--objdump", type=Path, help="override IronGate's local LLVM path")
    args = parser.parse_args()
    import os
    os.environ.setdefault("SIM_NOPAUSE", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "irongate"))
    import numpy as np
    import card, isa
    if args.objdump:
        isa.OBJDUMP = str(args.objdump.resolve())
    p, top, tx0, tx1, status = (1 << 44 | i << 20 for i in range(5))
    tag = 0xfffc1234
    ids = np.arange(512, dtype=np.uint32) + 65024
    for co, symbol, wide in [(args.stock, "vj_q4_scan_share", False),
                             (args.long, "vj_q4_scan_share_qsa512k_v1", True)]:
        code = isa.Code(str(co))
        for high in ([False, True] if wide else [False]):
            words = len(ids) if wide else len(ids) // 2
            # 65535 is a valid stock ID; the extra long-only case tests IDs above 65535.
            inp = ids + (65536 if high else 0)
            guard = np.uint64(0xfacefeeddeadcafe)
            a = np.full(words + 1, guard, dtype=np.uint64)
            b = a.copy()
            pos = np.array([4 * (int(inp[-1]) + 1) - 1], dtype=np.uint32)
            mem = [(p, pos), (top, inp), (tx0, a), (tx1, b), (status, np.zeros(1, np.uint32))]
            ka = struct.pack("<6Q6I", p, top, tx0, tx1, 0, status, 1, 0, 1, tag, len(ids), 0)
            result = card.launch(code, symbol, ka, (256, 1, 1), (256, 1, 1),
                                 [(va, data.view(np.uint8)) for va, data in mem], threads=1, dry=False)
            packed = inp.astype(np.uint64) if wide else inp[::2].astype(np.uint64) | (inp[1::2].astype(np.uint64) << 16)
            expected = (np.uint64(tag) << np.uint64(32)) | packed
            if (not np.array_equal(a[:-1], expected) or not np.array_equal(a, b)
                    or a[-1] != guard or mem[-1][1][0] != 0):
                raise ValueError(f"{symbol}: selected IDs, dispatch tag or guard mismatch")
            print(f"PASS {symbol}: {len(ids)} IDs up to {inp[-1]}, two peers; "
                  f"FORECAST {result['us']:.3f} us (sender workgroup only)")


if __name__ == "__main__":
    main()
