#!/usr/bin/env python3
"""gen_synthetic.py -- the reference generator for the w19 two-region Engram layout.

Writes, in $WORK/syn/:

  split.safetensors     a *standard* safetensors file with the real
                        `layers.{1,14}.engram.embed.{weight,scale}` tensor pair per layer:
                        weight [N,256] F8_E4M3 then scale [N,8] F8_E8M0, in the same order and
                        with the same relative placement as model-00047/00048-of-00048.
  interleaved.bin       the layout w5/w9 wrongly assumed: 264-byte (256B fp8 + 8B e8m0) rows,
                        layer 1 rows [0,N), layer 14 rows [N,2N).  259,522,560 B, exactly the real
                        bytes of the split file, so the two are a byte-for-byte fair comparison.
  golden.bin            ground truth for a random sample of rows, extracted *from the file* using
                        nothing but the safetensors header (name -> dtype/shape/data_offsets) and
                        posix pread.  This is the independent implementation the C++ assembly is
                        checked against.

Byte content is w9's offset-derived pattern, pat(absolute_file_offset), so a read at the wrong
offset is detectable: the pattern is a function of position, not of row index.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

# ---- w9's pat(): low byte of splitmix-ish mix of the absolute file offset ----
M64 = (1 << 64) - 1
C1 = 0x9E3779B97F4A7C15
C2 = 0xBF58476D1CE4E5B9


def pat(o):
    """Reference implementation (scalar, matches the C++ pat() byte for byte)."""
    h = (o * C1) & M64
    h ^= h >> 29
    h = (h * C2) & M64
    h ^= h >> 32
    return h & 0xFF


def pat_block(base, n):
    """pat() vectorised over [base, base+n)."""
    o = np.arange(base, base + n, dtype=np.uint64)
    h = (o * np.uint64(C1)) & np.uint64(M64)
    h ^= h >> np.uint64(29)
    h = (h * np.uint64(C2)) & np.uint64(M64)
    h ^= h >> np.uint64(32)
    return (h & np.uint64(0xFF)).astype(np.uint8)


def write_pattern(f, base, n, chunk=1 << 20):
    """Writes pat(base+i) for i in [0,n) to the current position of f."""
    done = 0
    while done < n:
        m = min(chunk, n - done)
        f.write(pat_block(base + done, m).tobytes())
        done += m


def build_safetensors(path, n_rows, layer_ids, row_bytes=264, w_bytes=256, s_bytes=8):
    """Two tensors per layer, weight before scale, exactly like the real shards."""
    tensors = {}
    off = 0
    order = []
    for lid in layer_ids:
        wname = "layers.%d.engram.embed.weight" % lid
        sname = "layers.%d.engram.embed.scale" % lid
        tensors[wname] = {"dtype": "F8_E4M3", "shape": [n_rows, w_bytes],
                          "data_offsets": [off, off + n_rows * w_bytes]}
        order.append((wname, n_rows * w_bytes))
        off += n_rows * w_bytes
        tensors[sname] = {"dtype": "F8_E8M0", "shape": [n_rows, s_bytes],
                          "data_offsets": [off, off + n_rows * s_bytes]}
        order.append((sname, n_rows * s_bytes))
        off += n_rows * s_bytes
    assert off == len(layer_ids) * n_rows * row_bytes

    hdr = json.dumps(tensors, separators=(",", ":"), sort_keys=True).encode()
    pad = (8 - (len(hdr) % 8)) % 8
    hdr += b" " * pad  # safetensors pads the header to a multiple of 8 with spaces
    header_len = len(hdr)
    data_base = 8 + header_len

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", header_len))
        f.write(hdr)
        pos = 0
        for _name, nbytes in order:  # content is a function of the absolute file offset
            write_pattern(f, data_base + pos, nbytes)
            pos += nbytes
        f.flush()
        os.fsync(f.fileno())
    return header_len, tensors, data_base


def build_interleaved(path, n_rows, layer_ids, row_bytes=264):
    total = len(layer_ids) * n_rows * row_bytes
    with open(path, "wb") as f:
        write_pattern(f, 0, total)
        f.flush()
        os.fsync(f.fileno())
    return total


# ---------------------------------------------------------------- header-only reading (ground truth)
def read_header(path):
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(header_len).decode())
    return header_len, hdr


def read_rows_via_header(path, header_len, hdr, name_w, name_s, rows, out):
    """Extracts (weight[w_bytes] || scale[s_bytes]) for `rows` using only the header.

    This is the reference semantics a plain safetensors reader would produce: two tensors, each
    indexed by row with `shape[1]` bytes per row, based at 8 + header_len + data_offsets[0].
    """
    base = 8 + header_len
    tw, ts = hdr[name_w], hdr[name_s]
    w_row = tw["shape"][1]
    s_row = ts["shape"][1]
    with open(path, "rb") as f:
        for i, r in enumerate(rows):
            f.seek(base + tw["data_offsets"][0] + r * w_row)
            out[i, :w_row] = np.frombuffer(f.read(w_row), dtype=np.uint8)
            f.seek(base + ts["data_offsets"][0] + r * s_row)
            out[i, w_row:w_row + s_row] = np.frombuffer(f.read(s_row), dtype=np.uint8)
    return w_row + s_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "syn"))
    ap.add_argument("--rows", type=int, default=491520,
                    help="rows per layer (491520 -> a ~256 MB split file, like w9's temp table)")
    ap.add_argument("--golden-per-layer", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1214)
    args = ap.parse_args()

    os.makedirs(args.dir, exist_ok=True)
    n = args.rows
    layers = [1, 14]
    split = os.path.join(args.dir, "split.safetensors")
    inter = os.path.join(args.dir, "interleaved.bin")
    golden = os.path.join(args.dir, "golden.bin")

    # sanity: the vectorised pattern must equal the scalar one
    blk = pat_block(12345, 512)
    assert all(int(blk[i]) == pat(12345 + i) for i in range(512)), "pattern mismatch"

    header_len, tensors, data_base = build_safetensors(split, n, layers)
    total = build_interleaved(inter, n, layers)
    print("split.safetensors : %d B (header_len %d, data base %d)" % (os.path.getsize(split), header_len, data_base))
    print("interleaved.bin   : %d B" % total)
    for name, t in sorted(tensors.items()):
        print("  %-34s %-8s %s  data_offsets %s  file %d..%d"
              % (name, t["dtype"], t["shape"], t["data_offsets"],
                 data_base + t["data_offsets"][0], data_base + t["data_offsets"][1]))
    # the two layouts must cost the same *table* bytes (the split file only adds its header)
    assert os.path.getsize(split) - data_base == total, "the two layouts must cost the same bytes"

    # ---- golden: sampled rows read back through the header only
    rng = np.random.default_rng(args.seed)
    recs = []
    for lid in layers:
        wname = "layers.%d.engram.embed.weight" % lid
        sname = "layers.%d.engram.embed.scale" % lid
        rows = np.unique(rng.integers(0, n, size=args.golden_per_layer)).astype(np.int64)
        buf = np.zeros((len(rows), 264), dtype=np.uint8)
        got = read_rows_via_header(split, header_len, json.loads(
            open(split, "rb").read()[8:8 + header_len].decode()), wname, sname, rows, buf)
        assert got == 264
        for i, r in enumerate(rows):
            recs.append((lid, int(r), buf[i]))
    with open(golden, "wb") as f:
        f.write(struct.pack("<I", len(recs)))
        for lid, r, row in recs:
            f.write(struct.pack("<II", lid, r))
            f.write(row.tobytes())
    print("golden.bin        : %d records (%d B)" % (len(recs), os.path.getsize(golden)))

    # independent cross-check of the golden extraction against pat()
    hdr = json.loads(open(split, "rb").read()[8:8 + header_len].decode())
    checks = 0
    for lid, r, row in recs[:64]:
        woff = data_base + hdr["layers.%d.engram.embed.weight" % lid]["data_offsets"][0] + r * 256
        soff = data_base + hdr["layers.%d.engram.embed.scale" % lid]["data_offsets"][0] + r * 8
        for i in range(256):
            assert row[i] == pat(woff + i), "weight byte mismatch"
        for i in range(8):
            assert row[256 + i] == pat(soff + i), "scale byte mismatch"
        checks += 1
    print("golden pattern cross-check: %d records, OK" % checks)

    meta = {"rows": n, "layers": layers, "header_len": header_len, "data_base": data_base,
            "split": split, "interleaved": inter, "golden": golden,
            "bytes": total, "tensors": tensors}
    with open(os.path.join(args.dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    print("meta.json         : written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
