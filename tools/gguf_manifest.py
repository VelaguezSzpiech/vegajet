#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Write a header manifest of a (split) GGUF: every metadata key and every tensor's name, GGML type and shape,
per shard, with no payload and no file path. tests/test_universal_e2e rebuilds sparse GGUF files from these, so the
real tensor inventory is tested in CI without the multi-GB models.

  python3 tools/gguf_manifest.py <first shard> > tests/fixtures/gguf_headers/<name>.manifest

Line format (tab separated):
  S <split_count> <split.no of the first file listed>
  K <shard> <key> <gguf value type> <value>            scalars
  A <shard> <key> <element type> <n> <v0> <v1> ...      arrays of at most 256 elements (longer ones are dropped,
                                                        tokenizer vocabularies included)
  T <shard> <name> <ggml type> <ne0> [<ne1> ...]
"""
import re
import struct
import sys

SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
MAX_ARRAY = 256
# Not needed to rebuild the structure and not wanted in a committed fixture: templates are large, quantization
# provenance names local files.
DROP = ("tokenizer.chat_template", "quantize.")


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def rstr(f):
    return f.read(rd(f, "Q")).decode("utf-8", "replace")


def esc(s):
    return s.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")


def read(path, shard, out):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(path + ": not GGUF")
        rd(f, "I")
        nt, nkv = rd(f, "Q"), rd(f, "Q")
        count, no = 1, 0
        for _ in range(nkv):
            k = rstr(f)
            t = rd(f, "I")
            keep = not k.startswith(DROP)
            if t == 9:
                et, n = rd(f, "I"), rd(f, "Q")
                if et == 8:
                    vals = [rstr(f) for _ in range(n)]
                    if n <= MAX_ARRAY and keep:
                        out.append("A\t%d\t%s\t8\t%d\t%s" % (shard, k, n, "\t".join(esc(v) for v in vals)))
                else:
                    sz = struct.calcsize("<" + SC[et])
                    raw = f.read(sz * n)
                    if n <= MAX_ARRAY and keep:
                        vals = struct.unpack("<%d%s" % (n, SC[et]), raw)
                        out.append("A\t%d\t%s\t%d\t%d\t%s" % (shard, k, et, n, "\t".join(repr(v if et != 7 else int(v)) for v in vals)))
            elif t == 8:
                v = rstr(f)
                if keep:
                    out.append("K\t%d\t%s\t8\t%s" % (shard, k, esc(v)))
            else:
                v = rd(f, SC[t])
                if k == "split.count":
                    count = v
                if k == "split.no":
                    no = v
                if keep:
                    out.append("K\t%d\t%s\t%d\t%r" % (shard, k, t, int(v) if t == 7 else v))
        for _ in range(nt):
            name = rstr(f)
            nd = rd(f, "I")
            ne = [rd(f, "Q") for _ in range(nd)]
            ty = rd(f, "I")
            rd(f, "Q")
            out.append("T\t%d\t%s\t%d\t%s" % (shard, name, ty, "\t".join(str(x) for x in ne)))
    return count, no


def main():
    first = sys.argv[1]
    out = []
    count, no = read(first, 0, out)
    if count > 1 and no == 0:
        m = list(re.finditer(r"-(\d{5})-of-(\d{5})", first))[-1]
        for s in range(1, count):
            read(first[: m.start(1)] + "%05d" % (s + 1) + first[m.end(1):], s, out)
    print("S\t%d\t%d" % (count, no))
    print("\n".join(out))


if __name__ == "__main__":
    main()
