#!/usr/bin/env python3
"""Slice a 2-layer exact-geometry DS4.1 .vjpack from Recipe D (strictly read-only source).

Keeps layers 0 and 1 (covering standard MoE + CSA2 + Indexer + Engram + mHC + embed + lm_head)
so C++ lowering, BAR0 AllReduce, AQL replay (reuse=1), and VJ_PARITY_TRACE=1 validate in ~2-3s
before touching the full 88.6 GB 40-layer pack.
"""
import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

LAYER_RE = re.compile(r"^(?:model\.)?(?:layers|blk)\.(\d+)\.")
MTP_RE = re.compile(r"^(?:model\.)?(?:mtp|nextn)\.")


def read_idx(idx_path: Path):
    data = idx_path.read_bytes()
    magic = data[:8]
    version, n_entries, data_bytes = struct.unpack_from("<IQQ", data, 8)
    off = 28
    entries = []
    for _ in range(n_entries):
        (nlen,) = struct.unpack_from("<I", data, off)
        off += 4
        name = data[off : off + nlen].decode("utf-8")
        off += nlen
        offset, nbytes, rows, cols, group, fmt, disk_type, flags = struct.unpack_from("<QQQQIIII", data, off)
        off += 48
        entries.append(
            {
                "name": name,
                "offset": offset,
                "bytes": nbytes,
                "rows": rows,
                "cols": cols,
                "group": group,
                "format": fmt,
                "disk_type": disk_type,
                "flags": flags,
            }
        )
    return magic, version, data_bytes, entries


def write_idx(idx_path: Path, magic: bytes, version: int, data_bytes: int, entries):
    buf = bytearray()
    buf += magic
    buf += struct.pack("<IQQ", version, len(entries), data_bytes)
    for e in entries:
        nb = e["name"].encode("utf-8")
        buf += struct.pack("<I", len(nb))
        buf += nb
        buf += struct.pack(
            "<QQQQIIII",
            e["offset"],
            e["bytes"],
            e["rows"],
            e["cols"],
            e["group"],
            e["format"],
            e["disk_type"],
            e["flags"],
        )
    idx_path.write_bytes(bytes(buf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d")
    ap.add_argument("--out", default="/srv/dev-bulk/vj-ds41-swarm/packs/ds41-twin2")
    ap.add_argument("--layers", default="0,1", help="Comma-separated source layer indices to keep (remapped to 0..k-1)")
    ap.add_argument("--keep-mtp", action="store_true", help="Also keep mtp.* drafter tensors")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    keep_layers = [int(x) for x in args.layers.split(",") if x.strip()]
    layer_remap = {old: new for new, old in enumerate(keep_layers)}
    n_new = len(keep_layers)

    manifest = json.loads((src / "pack.json").read_text())
    magic, version, orig_data_bytes, entries = read_idx(src / "pack.idx")

    # Select entries belonging to kept layers + non-layer globals (embed, final norm, lm_head)
    selected = []
    for e in entries:
        name = e["name"]
        m = LAYER_RE.match(name)
        if m:
            lid = int(m.group(1))
            if lid not in layer_remap:
                continue
            new_lid = layer_remap[lid]
            new_name = LAYER_RE.sub(lambda mm: mm.group(0).replace(f".{lid}.", f".{new_lid}."), name, count=1)
            ne = dict(e)
            ne["orig_offset"] = e["offset"]
            ne["name"] = new_name
            selected.append(ne)
        elif MTP_RE.match(name) or (e["flags"] & 1):
            if args.keep_mtp:
                ne = dict(e)
                ne["orig_offset"] = e["offset"]
                selected.append(ne)
        else:
            ne = dict(e)
            ne["orig_offset"] = e["offset"]
            selected.append(ne)

    out.mkdir(parents=True, exist_ok=True)
    src_data = src / manifest["data"]["shards"][0]
    out_data = out / "pack-0000.vjdata"

    # Stream copy exact tensor bytes (aligned to 64 B) from read-only Recipe D shard
    cur_off = 0
    new_entries = []
    with src_data.open("rb") as fin, out_data.open("wb") as fout:
        for e in selected:
            pad = (64 - (cur_off % 64)) % 64
            if pad:
                fout.write(b"\x00" * pad)
                cur_off += pad
            e["offset"] = cur_off
            fin.seek(e["orig_offset"])
            rem = e["bytes"]
            while rem > 0:
                chunk = fin.read(min(rem, 8 * 1024 * 1024))
                if not chunk:
                    raise RuntimeError(f"Short read copying {e['name']}")
                fout.write(chunk)
                rem -= len(chunk)
            cur_off += e["bytes"]
            new_entries.append(e)

    write_idx(out / "pack.idx", magic, version, cur_off, new_entries)

    # Update manifest for exact 2-layer geometry
    m2 = json.loads(json.dumps(manifest))
    m2["model"]["n_layer"] = n_new
    if "n_kv_layers" in m2["model"]:
        m2["model"]["n_kv_layers"] = n_new
    if "layers" in m2.get("structure", {}):
        orig_layers = m2["structure"]["layers"]
        m2["structure"]["layers"] = [orig_layers[old] for old in keep_layers if old < len(orig_layers)]
    if "prune" in m2 and "layers" in m2["prune"]:
        new_prune_layers = []
        for pl in m2["prune"]["layers"]:
            if isinstance(pl, list) and len(pl) == 2:
                lid, ids = pl[0], pl[1]
                if lid in layer_remap:
                    new_prune_layers.append([layer_remap[lid], ids])
            elif isinstance(pl, dict):
                lid = pl["layer"]
                if lid in layer_remap:
                    pl2 = dict(pl)
                    pl2["layer"] = layer_remap[lid]
                    new_prune_layers.append(pl2)
        m2["prune"]["layers"] = new_prune_layers
    if "external" in m2:
        new_ext = []
        for ex in m2["external"]:
            mm = LAYER_RE.match(ex["name"])
            if mm:
                lid = int(mm.group(1))
                if lid in layer_remap:
                    ex2 = dict(ex)
                    ex2["name"] = LAYER_RE.sub(lambda m0: m0.group(0).replace(f".{lid}.", f".{layer_remap[lid]}."), ex["name"], count=1)
                    new_ext.append(ex2)
            else:
                new_ext.append(ex)
        m2["external"] = new_ext

    # Reconcile formats & data totals
    m2["data"] = {"bytes": cur_off, "shards": ["pack-0000.vjdata"]}
    fmt_map = {
        0xFFFFFFFF: "verbatim",
        0xFFFFFFFE: "fp8_block",
    }
    # Preserve format names by looking up existing manifest formats/patterns or format ids
    # Note: pack.idx format codes match manifest format ordering when non-verbatim; recompute exact totals by matching name patterns
    # Keep manifest["formats"] updated accurately via exact entry byte sums
    fmt_counts = {}
    for e in new_entries:
        fid = e["format"]
        grp = e["group"]
        if fid == 0xFFFFFFFF:
            fname = "verbatim"
        elif fid == 0xFFFFFFFE:
            fname = "fp8_block"
        elif grp == 64:
            fname = "VJ_Q3_DOT8"
        elif grp == 32:
            fname = "VJ_Q4_DOT8"
        else:
            fname = "slice"
        key = (fname, grp)
        c, b = fmt_counts.get(key, (0, 0))
        fmt_counts[key] = (c + 1, b + e["bytes"])
    m2["formats"] = [
        {"format": k[0], "group": k[1], "tensors": v[0], "bytes": v[1]}
        for k, v in sorted(fmt_counts.items())
    ]

    # Patch config.json (copy, NOT symlink, so num_hidden_layers=n_new matches pack!)
    src_cfg = json.loads((src / "config.json").read_text())
    src_cfg["num_hidden_layers"] = n_new
    if not args.keep_mtp:
        src_cfg["num_nextn_predict_layers"] = 0
    if "engram_layers" in src_cfg and isinstance(src_cfg["engram_layers"], list):
        src_cfg["engram_layers"] = [layer_remap[l] for l in src_cfg["engram_layers"] if l in layer_remap]
    if "kv_sharing_layers" in src_cfg and isinstance(src_cfg["kv_sharing_layers"], list):
        src_cfg["kv_sharing_layers"] = [layer_remap[l] for l in src_cfg["kv_sharing_layers"] if l in layer_remap]
    (out / "config.json").write_text(json.dumps(src_cfg, indent=2) + "\n")

    # Keep manifest.source.dir pointing at the read-only source checkpoint so SafetensorsSet
    # reads model.safetensors.index.json metadata; pass --layers 0,1 to vegajet bench.
    (out / "pack.json").write_text(json.dumps(m2, indent=2) + "\n")

    # Symlink read-only tokenizer / encoding / engram hash tables
    for fname in ("tokenizer.json", "tokenizer_config.json", "encoding", "engram_hash_tables.bin"):
        sp = src / fname
        dp = out / fname
        if sp.exists() or sp.is_symlink():
            if dp.exists() or dp.is_symlink():
                dp.unlink()
            os.symlink(os.path.realpath(str(sp)), str(dp))

    print(
        f"[build_twin2_pack] OK: {out} | layers={keep_layers} -> {n_new}L | "
        f"tensors={len(new_entries)} | payload={cur_off / (1024**3):.2f} GiB"
    )


if __name__ == "__main__":
    main()
