"""Resolve per-tensor byte offsets inside a `vj-sub4-pack` v2 payload.

The w16 shard-5 pack (`pack-shard5-full/`) was written by `tools/vj_fp8_pack.cpp` with
`--no-index`, so `pack.idx` does not exist and only `pack.json` (pattern list) + the payload
shard are on disk.  The writer streams every kept tensor into the payload in **lexicographic
name order** (`std::sort(jobs, by name)` at tools/vj_fp8_pack.cpp:1303) with no padding
(`man.data_bytes == sum(format bytes)`), so the offset of a tensor is the running sum of the
stored sizes of the tensors that sort before it.  This module rebuilds that map and refuses
to return a result unless the running sum reproduces `pack.json:data.bytes` exactly.

Stored geometry per pattern (core/quant_repacker.cpp):
  verbatim                  -> bytes_each == source nbytes
  slice                     -> rows*cols*sizeof(src_dtype) of the sliced geometry
  VJ_Q4_DOT8 group 32       -> rows*cols/2 (8 signed nibbles/word) then rows*cols/32 fp16 scales
  VJ_Q2/Q3_DOT8 group 64/128-> rows*cols/32*bits words + 4 guard words, then rows*cols/group
                               interleaved {fp16 scale | fp16 zero} words
"""
import json
import struct

DT_SIZE = {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1,
           "I32": 4, "F4_E2M1FN": 1}


def fold_name(name):
    """pack.json pattern names replace every run of digits with a single 'N'."""
    out, i = [], 0
    while i < len(name):
        if name[i].isdigit():
            while i < len(name) and name[i].isdigit():
                i += 1
            out.append("N")
            continue
        out.append(name[i])
        i += 1
    return "".join(out)


def stored_shape(src_shape, src_dtype, fmt):
    """Rows/cols of the stored image.

    I8-packed FP4 (2 codes/byte) and A8/K-slice formats describe the *logical* geometry,
    so the stored image uses the decoded column count.
    """
    rows = src_shape[0]
    cols = src_shape[1] if len(src_shape) > 1 else 1
    if src_dtype == "I8" and fmt in ("VJ_Q2_DOT8", "VJ_Q3_DOT8", "VJ_Q4_DOT8"):
        cols *= 2                      # two E2M1 codes per stored byte
    return rows, cols


def sub4_bytes(rows, cols, bits, group):
    return (rows * cols // 32 * bits + 4) * 4 + rows * cols // group * 4


def q4_bytes(rows, cols):
    return rows * cols // 2 + rows * cols // 32 * 2


def expected_bytes(pat, src_shape, src_dtype, src_nbytes):
    fmt = pat["format"]
    if fmt == "verbatim":
        return src_nbytes
    if fmt == "slice":
        return pat["rows"] * pat["cols"] * DT_SIZE[src_dtype]
    rows, cols = pat["rows"], pat["cols"]
    if fmt == "VJ_Q2_DOT8":
        return sub4_bytes(rows, cols, 2, pat["group"])
    if fmt == "VJ_Q3_DOT8":
        return sub4_bytes(rows, cols, 3, pat["group"])
    if fmt == "VJ_Q4_DOT8":
        return q4_bytes(rows, cols)
    raise SystemExit("unknown format " + fmt)


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    tensors = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        tensors[k] = {"dtype": v["dtype"], "shape": v["shape"], "nbytes": b - a,
                      "offset": base + a}
    return tensors


class PackMap:
    def __init__(self, pack_dir, source_safetensors):
        self.dir = pack_dir
        with open(pack_dir + "/pack.json") as f:
            self.man = json.load(f)
        self.src = read_header(source_safetensors)
        self.entries = {}          # name -> (offset, bytes, pattern)
        self._build()

    def _build(self):
        pats = {}
        for p in self.man["patterns"]:
            pats.setdefault(p["pattern"], []).append(p)
        # A folded name can hold several patterns: routed w1/w3 and w2 differ only in orientation
        # (2304x5120 vs 5120x2304) and, for w1/w3-Q2 vs w2-Q2, not even in byte count, so the
        # stored (rows, cols) must match before the byte count is trusted.
        # expert keep lists: name -> dropped?
        prune = {int(l): set(int(e) for e in keep)
                 for l, keep in self.man.get("prune", {}).get("layers", [])}

        def dropped(name):
            parts = name.split(".")
            if len(parts) > 5 and parts[0] == "layers" and parts[3] == "experts":
                layer, expert = int(parts[1]), int(parts[4])
                if layer in prune:
                    n_experts = 384
                    if expert >= n_experts:
                        return True
                    return expert not in prune[layer]
            return False

        kept = []
        for name in sorted(self.src):
            if dropped(name):
                continue
            d = self.src[name]
            cand = pats.get(fold_name(name))
            if not cand:
                continue           # a consumed scale companion / unmodelled tensor
            srows, scols = stored_shape(d["shape"], d["dtype"], cand[0]["format"])
            hits = []
            for p in cand:
                if p["format"] == "verbatim":
                    if (p["rows"], p["cols"]) == (srows, scols) and \
                            p["bytes_each"] == d["nbytes"]:
                        hits.append(p)
                elif p["format"] == "slice":
                    if p["cols"] == scols and 0 < p["rows"] <= srows:
                        hits.append(p)
                elif (p["rows"], p["cols"]) == (srows, scols) and \
                        expected_bytes(p, d["shape"], d["dtype"], d["nbytes"]) == p["bytes_each"]:
                    hits.append(p)
            if len(hits) != 1:
                raise SystemExit("%d pattern geometries match %s (%s %s)"
                                 % (len(hits), name, d["dtype"], d["shape"]))
            hit = hits[0]
            n = expected_bytes(hit, d["shape"], d["dtype"], d["nbytes"])
            kept.append((name, n, hit))

        off = 0
        for name, n, hit in kept:
            self.entries[name] = (off, n, hit)
            off += n
        self.total = off
        man_total = self.man["data"]["bytes"]
        if off != man_total:
            raise SystemExit("payload reconstruction mismatch: walked %d bytes, manifest says %d"
                             % (off, man_total))
        self.n_tensors = len(kept)

    def entry(self, name):
        return self.entries[name]

    def read(self, name):
        off, n, pat = self.entries[name]
        with open(self.dir + "/" + self.man["data"]["shards"][0], "rb") as f:
            f.seek(off)
            return f.read(n), pat
