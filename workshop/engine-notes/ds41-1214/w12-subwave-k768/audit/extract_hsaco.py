#!/usr/bin/env python3
"""Extract the embedded gfx906 code object (.hsaco) from a HIP host object.

Reads only files that live under $WORK (plus the LLVM binaries in /opt/rocm). No GPU is
touched: this is pure byte parsing of the __CLANG_OFFLOAD_BUNDLE__ blob that hipcc leaves in
the .hip_fatbin section.

  usage: extract_hsaco.py <host.o> <out.hsaco> [gfx906]
"""
import struct
import subprocess
import sys
import os

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
OBJCOPY = "/opt/rocm-6.4.1/lib/llvm/bin/llvm-objcopy"


def dump_section(obj, section):
    out = obj + "." + section.strip(".")
    subprocess.run([OBJCOPY, "--dump-section", "%s=%s" % (section, out), obj], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(out, "rb") as f:
        data = f.read()
    os.unlink(out)
    return data


def parse_bundle(blob):
    assert blob.startswith(MAGIC), "not an offload bundle"
    off = len(MAGIC)
    (n,) = struct.unpack_from("<Q", blob, off)
    off += 8
    entries = []
    for _ in range(n):
        start, size, idlen = struct.unpack_from("<QQQ", blob, off)
        off += 24
        tid = blob[off:off + idlen].decode()
        off += idlen
        entries.append((tid, start, size))
    return entries


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    host_obj, out = sys.argv[1], sys.argv[2]
    want = sys.argv[3] if len(sys.argv) > 3 else "gfx906"
    blob = dump_section(host_obj, ".hip_fatbin")
    for tid, start, size in parse_bundle(blob):
        if want in tid:
            with open(out, "wb") as f:
                f.write(blob[start:start + size])
            print("%s -> %s  (%d B, target %s)" % (host_obj, out, size, tid))
            return 0
    print("no bundle for %s" % want)
    return 1


if __name__ == "__main__":
    sys.exit(main())
