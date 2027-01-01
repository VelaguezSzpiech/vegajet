# SPDX-License-Identifier: AGPL-3.0-only
"""Usage: python3 tools/hy41_draft_anchor.py PART1.gguf en.hyg [more.hyg ...] | test_hy41_draft_anchor"""
import sys
import math
from hy41_dfly_ref import Target
from hy41_golden import read


def main():
    out = sys.stdout.buffer
    t = Target(sys.argv[1])
    for key, n in [('hc_fn', 12288*4), ('hc_scale', 1), ('hc_base', 4), ('norm', 3072)]:
        dims, fmt, offset = t.t['output_' + key + '.weight']
        if fmt != 0 or math.prod(dims) != n:
            raise ValueError(key)
        off = t.base + offset
        out.write(t.map[off:off+4*n])
    for path in sys.argv[2:]:
        r = read(path)
        positions = sorted(p for name, layer, p in r if (name, layer) == ('result_norm', -1))
        if not positions:
            raise ValueError(path)
        for p in positions:
            x, y = r['l_out', 41, p], r['result_norm', -1, p]
            if x.shape != (4, 3072) or y.shape != (3072,) or x.dtype != 'float32' or y.dtype != 'float32':
                raise ValueError((path, p))
            print(path, p, file=sys.stderr)
            out.write(b'R' + x.tobytes() + y.tobytes())


if __name__ == '__main__':
    main()
