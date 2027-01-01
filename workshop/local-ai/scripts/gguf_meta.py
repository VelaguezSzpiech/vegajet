#!/usr/bin/env python3
"""Read GGUF header metadata without loading weights.

Purpose: prove or disprove that a set of shard files is one coherent model -- checking
split.no / split.count / general.name / tensor counts instead of trusting filenames.

Usage:
  python3 scripts/gguf_meta.py FILE [FILE ...]
  python3 scripts/gguf_meta.py --shards PREFIX      # expands PREFIX-0000N-of-0000M.gguf
"""
import argparse
import glob
import os
import struct
import sys

# ggml value types -> struct code (arrays and strings handled separately)
SCALAR = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
}
TYPES = {
    0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32",
    7: "bool", 8: "str", 9: "array", 10: "u64", 11: "i64", 12: "f64",
}
GGML_TYPE = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8",
    25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
    31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8", 34: "TQ1_0", 35: "TQ2_0",
    39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}

# ggml type -> (elements per block, bytes per block); from ggml/include/ggml.h traits
BLOCKS = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8),
    "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
    "F8_E4M3": (1, 1),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ2_S": (256, 82),
    "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ1_S": (256, 50),
    "IQ1_M": (256, 56), "IQ4_NL": (32, 18), "IQ4_XS": (256, 136),
    "TQ1_0": (256, 54), "TQ2_0": (256, 66),
    "Q4_0_4_4": (32, 18), "Q4_0_4_8": (32, 18), "Q4_0_8_8": (32, 18),
    "MXFP4": (32, 17), "NVFP4": (64, 36),
    "Q1_0": (128, 18), "Q2_0": (64, 18),
}


def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))[0]


def rd_str(f):
    n = rd(f, "<Q")
    return f.read(n).decode("utf-8", "replace")


def rd_value(f, vtype):
    if vtype == 8:
        return rd_str(f)
    if vtype == 9:
        atype = rd(f, "<I")
        n = rd(f, "<Q")
        if atype == 8:          # array of strings: read but keep only the first few
            vals = [rd_str(f) for _ in range(n)]
            return f"[{n} x str] " + ", ".join(vals[:4]) + (" ..." if n > 4 else "")
        code = SCALAR.get(atype)
        if code is None:
            raise ValueError(f"unknown array elem type {atype}")
        size = struct.calcsize(code)
        f.seek(n * size, 1)
        return f"[{n} x {TYPES.get(atype, atype)}]"
    code = SCALAR.get(vtype)
    if code is None:
        raise ValueError(f"unknown value type {vtype}")
    return rd(f, code)


def read_meta(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return {"error": f"not GGUF (magic={magic!r})"}
        version = rd(f, "<I")
        n_tensors = rd(f, "<Q")
        n_kv = rd(f, "<Q")
        meta = {}
        for _ in range(n_kv):
            key = rd_str(f)
            vtype = rd(f, "<I")
            meta[key] = rd_value(f, vtype)
        tcount = {}
        tensors = []
        for _ in range(n_tensors):
            tname = rd_str(f)
            nd = rd(f, "<I")
            dims = [rd(f, "<Q") for _ in range(nd)]
            t = rd(f, "<I")
            off = rd(f, "<Q")
            label = GGML_TYPE.get(t, str(t))
            tcount[label] = tcount.get(label, 0) + 1
            tensors.append((tname, dims, label, off))

        header_end = f.tell()
        align = meta.get("general.alignment") or 32
        data_start = (header_end + align - 1) // align * align

    # --- byte-extent check: every tensor must fit inside the file ---
    fsize = os.path.getsize(path)
    total = 0
    max_end = 0
    unknown = []
    for tname, dims, label, off in tensors:
        nel = 1
        for d in dims:
            nel *= d
        blk = BLOCKS.get(label)
        if blk is None or nel % blk[0]:
            unknown.append(f"{tname}({label},nel={nel})")
            continue
        nbytes = nel // blk[0] * blk[1]
        total += nbytes
        max_end = max(max_end, off + nbytes)

    avail = fsize - data_start
    slack = avail - max_end
    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "name": meta.get("general.name"),
        "file_type": meta.get("general.file_type"),
        "arch": meta.get("general.architecture"),
        "split_no": meta.get("split.no"),
        "split_count": meta.get("split.count"),
        "split_tensors": meta.get("split.tensors.count"),
        "quant_types": tcount,
        "tensor_bytes": total,
        "data_avail": avail,
        "slack": slack,
        "unknown_types": unknown[:5],
        # a shard holding metadata only (split puts all metadata in shard 0) has no
        # tensor data to verify, so it is complete by definition
        "complete": bool(not unknown and (n_tensors == 0 or 0 <= slack < 4096)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", help="expand PREFIX-0000N-of-0000M.gguf")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()

    files = list(a.files)
    if a.shards:
        files += sorted(glob.glob(a.shards + "-0000*-of-0000*.gguf"))
    if not files:
        print("no files", file=sys.stderr)
        return 2

    groups = {}
    for p in files:
        try:
            m = read_meta(p)
        except Exception as exc:  # noqa: BLE001
            print(f"{p}\n  ERROR {exc}")
            continue
        short = p.rsplit("/", 1)[-1]
        print(f"{short}")
        for k in ("error", "name", "arch", "file_type", "version", "n_tensors",
                  "split_no", "split_count", "split_tensors",
                  "tensor_bytes", "data_avail", "slack", "unknown_types", "complete"):
            if k in m:
                print(f"  {k:14s} {m[k]}")
        print(f"  quant_types    {m.get('quant_types')}")
        # only shard 0 carries general.name, so group by split_count alone
        groups.setdefault(m.get("split_count"), []).append((m.get("split_no"), m))

    print("\n=== coherence ===")
    ok = True
    for count, members in groups.items():
        nos = sorted(x for x, _ in members if x is not None)
        names = {m.get("name") for _, m in members if m.get("name")}
        expected = list(range(count)) if isinstance(count, int) else None
        names_ok = len(names) <= 1
        status = "COHERENT" if (expected is not None and nos == expected
                                and names_ok) else "NOT COHERENT"
        if status != "COHERENT":
            ok = False
        print(f"  {status}: split.count={count} present={nos} expected={expected} "
              f"name(s)={names or 'none'}")
        nts = [m.get("complete") for _, m in members]
        print(f"    every shard's tensors fit its file: "
              f"{'YES' if all(nts) else 'NO -> ' + str(nts)}")
        total = sum(m.get("tensor_bytes") or 0 for _, m in members)
        print(f"    summed tensor bytes: {total/2**30:.2f} GiB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
