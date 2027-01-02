#!/usr/bin/env python3
"""Dump the reconstructed tensor map of the w16 shard-5 pack as a TSV for the C++ parity test.

`pack-shard5-full/` has no `pack.idx` (written with `--no-index`), so `vjpack_offsets.PackMap`
rebuilds the offsets from `pack.json` + the writer's streaming order and refuses to return
unless the walk reproduces `data.bytes` exactly.

Usage: dump_pack_index.py <pack-dir> <source-safetensors> <out.tsv>
Columns: name  offset  bytes  format  group  rows  cols
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from vjpack_offsets import PackMap  # noqa: E402


def main(argv):
    if len(argv) != 4:
        raise SystemExit(__doc__)
    pm = PackMap(argv[1], argv[2])
    with open(argv[3], "w") as f:
        f.write("# name\toffset\tbytes\tformat\tgroup\trows\tcols\n")
        f.write("# payload\ttensors\t%d\ttotal\t%d\n" % (pm.n_tensors, pm.total))
        for name in sorted(pm.entries):
            off, n, pat = pm.entries[name]
            f.write("%s\t%d\t%d\t%s\t%d\t%d\t%d\n" % (name, off, n, pat["format"],
                                                     pat["group"], pat["rows"], pat["cols"]))
    print("wrote %s: %d tensors, %d bytes (manifest %d)"
          % (argv[3], pm.n_tensors, pm.total, pm.man["data"]["bytes"]))


if __name__ == "__main__":
    main(sys.argv)
