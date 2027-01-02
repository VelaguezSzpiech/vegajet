#!/usr/bin/env python3
"""extract_hsaco.py -- pull the gfx906 code object out of a clang offload bundle.

TheRock 7.12's `amdclang++` has no `--genco`, so a device-only compile (`--cuda-device-only -c`) emits a
`__CLANG_OFFLOAD_BUNDLE__` blob holding the host entry plus the gfx906 `.hsaco`. This parses that container and
writes the code object. Pure byte parsing, nothing executed, no GPU, no /dev/kfd.

  usage: extract_hsaco.py <bundle.o> <out.hsaco> [gfx906]
"""
import struct
import sys

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def parse(blob):
    if not blob.startswith(MAGIC):
        raise SystemExit("not an offload bundle")
    off = len(MAGIC)
    (n,) = struct.unpack_from("<Q", blob, off)
    off += 8
    out = []
    for _ in range(n):
        start, size, idlen = struct.unpack_from("<QQQ", blob, off)
        off += 24
        ident = blob[off:off + idlen].decode()
        off += idlen
        out.append((ident, start, size))
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    want = sys.argv[3] if len(sys.argv) > 3 else "gfx906"
    blob = open(src, "rb").read()
    entries = parse(blob)
    for ident, start, size in entries:
        print("  bundle entry: %-40s %8d B" % (ident, size))
    chosen = [e for e in entries if want in e[0]]
    if not chosen:
        raise SystemExit("no %s entry in the bundle" % want)
    ident, start, size = chosen[0]
    open(dst, "wb").write(blob[start:start + size])
    print("  wrote %s (%d B) from %r" % (dst, size, ident))


if __name__ == "__main__":
    main()
