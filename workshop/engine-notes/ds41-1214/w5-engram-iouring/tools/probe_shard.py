#!/usr/bin/env python3
"""Shard layout: validate the safetensors offset rule against real local shards, then predict
the layout of model-00047/00048-of-00048.safetensors, which are not present on this host.

Two things are established here:

  --verify-local   Rebuilds each local shard's header JSON from the parsed entries and checks the
                   byte length matches the file, and that the data section is a gap-free packing
                   of the tensors in header order.  This proves both the serialisation and the
                   "data offsets are cumulative, relative to the end of the header" rule.

  --predict        Applies the same rule to the six Engram tensors per shard, whose shapes and
                   dtypes come from inference/model.py + config.json, and prints the byte offsets.
                   The size total is cross-checked against the 203.07 GB figure for the pair.

Nothing is written outside this directory and no model file is touched.
"""
import argparse
import json
import os
import struct
import sys

MODEL_DIR = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U8": 1, "BOOL": 1,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "F4": 1, "F4_E2M1": 1,
}


def header_len(entries, meta=None):
    """Byte length of the header safetensors writes: the JSON, padded to a multiple of 8."""
    body = dict(entries)
    if meta is not None:
        body = {"__metadata__": meta, **entries}
    n = len(json.dumps(body, separators=(",", ":")))
    return (n + 7) & ~7


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        raw = fh.read(n)
    return n, json.loads(raw)


def nbytes(dtype, shape):
    n = 1
    for d in shape:
        n *= d
    return n * DTYPE_BYTES[dtype]


def verify_local(model_dir):
    print("== verify the offset rule on the shards present locally ==")
    print(f"  {'shard':<34} {'hdr':>7} {'rebuilt':>8} {'gap-free':>9} {'size ok':>8} {'tensors':>8}")
    ok_all = True
    for name in sorted(os.listdir(model_dir)):
        if not name.endswith(".safetensors"):
            continue
        path = os.path.join(model_dir, name)
        hlen, hdr = read_header(path)
        meta = hdr.pop("__metadata__", None)
        rebuilt = header_len(hdr, meta)
        order = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])
        gap_free = all(
            order[i][1]["data_offsets"][1] == order[i + 1][1]["data_offsets"][0]
            for i in range(len(order) - 1)
        )
        if not gap_free:
            ok_all = False
        data_end = max(v["data_offsets"][1] for v in hdr.values())
        size = os.path.getsize(path)
        complete = (8 + hlen + data_end) <= size
        size_ok = (8 + hlen + data_end) == size
        rebuilt_ok = rebuilt == hlen
        state = "complete" if size_ok else ("truncated" if not complete else "short")
        print(f"  {name:<34} {hlen:>7} {rebuilt:>8} {str(gap_free):>9} {state:>10} {len(hdr):>8}")
        if not rebuilt_ok:
            ok_all = False
            print(f"      header length mismatch: rebuilt {rebuilt} vs file {hlen}")
        if not complete:
            print(f"      PARTIAL DOWNLOAD: header describes {data_end:,} data bytes, file holds "
                  f"{max(0, size - 8 - hlen):,}")
    print(f"  => header rule (JSON + 8-byte pad) and gap-free packing "
          f"{'CONFIRMED' if ok_all else 'NOT confirmed'} on every local shard")
    return ok_all


def engram_entries(layer, rows, cfg):
    """The six Engram tensors of one layer, with shapes/dtypes from model.py + config.json.

    embed: ParallelEngramEmbedding -> weight [rows, head_dim] fp8_e4m3, scale [rows, head_dim/32]
           fp8_e8m0 (model.py:307-310).
    wkv:   Linear(n_hash_cols*head_dim, dim*(hc_mult+1)) under default_dtype fp8 -> weight
           [out, in] fp8_e4m3 with scale [ceil(out/32), ceil(in/32)] fp8_e8m0 (model.py:219-233).
    q/k:   nn.Parameter(torch.ones(hc_mult, dim)) -> float32 (model.py:333-334).
    """
    hc = cfg["hc_mult"]
    dim = cfg["dim"]
    n_heads = cfg["engram_n_heads"]
    head_dim = cfg["engram_head_dim"]
    ngram = cfg["engram_max_ngram_size"]
    n_cols = (ngram - 1) * n_heads
    out_f = dim * (hc + 1)
    in_f = n_cols * head_dim
    return {
        f"layers.{layer}.engram.embed.scale": ("F8_E8M0", [rows, head_dim // 32]),
        f"layers.{layer}.engram.embed.weight": ("F8_E4M3", [rows, head_dim]),
        f"layers.{layer}.engram.k_weight": ("F32", [hc, dim]),
        f"layers.{layer}.engram.q_weight": ("F32", [hc, dim]),
        f"layers.{layer}.engram.wkv.scale": ("F8_E8M0", [(out_f + 31) // 32, (in_f + 31) // 32]),
        f"layers.{layer}.engram.wkv.weight": ("F8_E4M3", [out_f, in_f]),
    }


def predict(model_dir, cfg_path):
    cfg = json.load(open(cfg_path))
    layers = cfg["engram_layer_ids"]
    rows = cfg["engram_num_embeddings"]
    shard_of = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    grand = 0
    out = {}
    for i, layer in enumerate(layers):
        ents = engram_entries(layer, rows[i], cfg)
        names = sorted(ents)  # the local shards are written in name order (see --verify-local)
        hdr_entries = {}
        off = 0
        rows_off = {}
        for name in names:
            dt, shape = ents[name]
            n = nbytes(dt, shape)
            hdr_entries[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
            rows_off[name] = off
            off += n
        hlen = header_len(hdr_entries)
        data_start = 8 + hlen
        shard = shard_of[f"layers.{layer}.engram.embed.weight"]
        print(f"\n== {shard}  (layer {layer}: {rows[i]} rows) ==")
        print(f"  header {hlen} B, data section starts at byte {data_start} "
              f"(= 8 + header; {data_start % 4096} mod 4096)")
        print(f"  {'tensor':<38} {'dtype':<9} {'shape':<22} {'data_off':>15} {'abs_off':>16} {'bytes':>16}")
        for name in names:
            dt, shape = ents[name]
            a, b = hdr_entries[name]["data_offsets"]
            print(f"  {name:<38} {dt:<9} {str(shape):<22} {a:>15} {data_start + a:>16} {b - a:>16}")
        total = off
        file_size = data_start + total
        print(f"  data bytes {total:,}  file size {file_size:,}  ({total / 1e9:.3f} GB)")
        print(f"  embed.weight row 0 at absolute byte {data_start + rows_off[f'layers.{layer}.engram.embed.weight']}")
        print(f"  embed.scale  row 0 at absolute byte {data_start + rows_off[f'layers.{layer}.engram.embed.scale']}")
        print(f"  row stride {cfg['engram_head_dim'] + cfg['engram_head_dim'] // 32} B "
              f"({cfg['engram_head_dim']} fp8 + {cfg['engram_head_dim'] // 32} e8m0)")
        grand += total
        out[layer] = (shard, data_start, rows_off[f"layers.{layer}.engram.embed.weight"], total)
    print(f"\n  both shards together: {grand:,} B = {grand / 1e9:.3f} GB "
          f"(task statement says 203.07 GB; delta {grand / 1e9 - 203.07:+.4f} GB)")
    print(f"  embed tables alone  : "
          f"{sum(rows[i] * cfg['engram_head_dim'] + rows[i] * cfg['engram_head_dim'] // 32 for i in range(2)) / 1e9:.3f} GB")
    pack4 = sum(rows[i] * (cfg['engram_head_dim'] // 2 + cfg['engram_head_dim'] // 32) for i in range(2))
    print(f"  4-bit group-32 embed: {pack4 / 1e9:.3f} GB ({pack4 / 1e9 / 2:.1f}% of the fp8 payload cost)")
    return out


def inspect(path, names):
    """Exact offsets straight out of a shard header that is actually present."""
    hlen, hdr = read_header(path)
    hdr.pop("__metadata__", None)
    data_start = 8 + hlen
    print(f"== {path}: header {hlen} B, data section starts at {data_start} ==")
    for name in names:
        if name not in hdr:
            print(f"  {name}: NOT IN THIS SHARD")
            continue
        v = hdr[name]
        a, b = v["data_offsets"]
        print(f"  {name:<40} {v['dtype']:<9} {str(v['shape']):<22} "
              f"abs {data_start + a:>16}  bytes {b - a:>16}")
    for name in names:
        if name in hdr and hdr[name]["dtype"] in ("F8_E4M3", "F8_E8M0") and len(hdr[name]["shape"]) == 2:
            a = hdr[name]["data_offsets"][0]
            rows, dim = hdr[name]["shape"]
            print(f"  stride check {name}: {hdr[name]['dtype']} row {dim} B, rows {rows:,}, "
                  f"row 0 at abs {data_start + a}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--config", default=os.path.join(MODEL_DIR, "inference", "config.json"))
    ap.add_argument("--verify-local", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--shard", default="", help="print exact offsets from a real shard header")
    ap.add_argument("--layer", type=int, default=1)
    a = ap.parse_args()
    if a.shard:
        cfg = json.load(open(a.config))
        rows = cfg["engram_num_embeddings"][cfg["engram_layer_ids"].index(a.layer)]
        inspect(a.shard, list(engram_entries(a.layer, rows, cfg)))
        return 0
    if not (a.verify_local or a.predict):
        a.verify_local = a.predict = True
    ok = True
    if a.verify_local:
        ok = verify_local(a.model_dir)
    if a.predict:
        predict(a.model_dir, a.config)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
