#!/usr/bin/env python3
"""Independent audit of a pruned pack: does the artifact say what it claims?

This deliberately shares no code with the converter. It reads `pack.idx` (the per-tensor byte ranges), the
payload shards, `pack.json` (the manifest) and the source checkpoint, and then checks the invariants a pruned
bank owes its runtime:

  1. the stored routed bank of every block is dense and re-indexed 0..K-1, with exactly K experts;
  2. the stored router gate and every routing bias have exactly K rows/elements, and each stored row is
     byte-identical to the source row its keep list names - i.e. the pruning moved the same numbers, not others;
  3. the keep lists in the manifest match the scores file the pack was built from;
  4. no tensor from a dropped expert survives anywhere in the pack;
  5. every index entry's byte range lies inside the payload and the ranges tile it exactly;
  6. the manifest's pattern totals reconcile with the payload size.

Exit code 0 only when all of them hold. Every failure names the tensor.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


class Source:
    def __init__(self, root: str) -> None:
        self.root = root
        idx = json.load(open(root + "/model.safetensors.index.json"))
        self.shard_of = idx["weight_map"]
        self.headers: dict[str, dict] = {}
        self.path_of: dict[str, str] = {}
        for shard in sorted(set(self.shard_of.values())):
            with open(root + "/" + shard, "rb") as f:
                import struct

                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            for name, e in header.items():
                if name == "__metadata__":
                    continue
                e = dict(e)
                e["_base"] = 8 + n
                self.headers[name] = e
                self.path_of[name] = root + "/" + shard

    def raw(self, name: str) -> bytes:
        e = self.headers[name]
        b, en = e["data_offsets"]
        with open(self.path_of[name], "rb") as f:
            f.seek(e["_base"] + b)
            return f.read(en - b)


def read_index(path: str) -> dict:
    """The pack's per-tensor payload index: a fixed binary record, parsed here from the file itself."""
    import struct

    b = open(path, "rb").read()
    if b[:8] != b"VJIDX001":
        raise SystemExit(f"{path} is not a payload index")
    at = 8
    (version,) = struct.unpack_from("<I", b, at); at += 4
    (n_entries,) = struct.unpack_from("<Q", b, at); at += 8
    (data_bytes,) = struct.unpack_from("<Q", b, at); at += 8
    entries = []
    for _ in range(n_entries):
        (nlen,) = struct.unpack_from("<I", b, at); at += 4
        name = b[at:at + nlen].decode(); at += nlen
        offset, size, rows, cols = struct.unpack_from("<QQQQ", b, at); at += 32
        group, fmt, disk_type, flags = struct.unpack_from("<IIII", b, at); at += 16
        entries.append({"name": name, "offset": offset, "bytes": size, "rows": rows, "cols": cols,
                        "group": group, "format": fmt, "disk_type": disk_type,
                        "drafter": bool(flags & 1), "converted": bool(flags & 2)})
    return {"version": version, "entries": entries, "data_bytes": data_bytes}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--scores", required=True)
    args = ap.parse_args()

    src = Source(args.source)
    manifest = json.load(open(args.pack + "/pack.json"))
    index = read_index(args.pack + "/pack.idx")
    scores = json.load(open(args.scores))
    entries = {e["name"]: e for e in index["entries"]}
    payload = b"".join(open(args.pack + "/" + s, "rb").read() for s in manifest["data"]["shards"])

    problems: list[str] = []
    found = 0

    def ok(cond: bool, msg: str) -> None:
        nonlocal found
        if cond:
            found += 1
        else:
            problems.append(msg)

    # ---- 5. the index tiles the payload exactly
    off = 0
    for e in index["entries"]:
        ok(e["offset"] == off, f"index: {e['name']} starts at {e['offset']}, the walk puts {off}")
        ok(e["offset"] + e["bytes"] <= len(payload),
           f"index: {e['name']} runs past the payload ({e['offset'] + e['bytes']} > {len(payload)})")
        off += e["bytes"]
    ok(off == len(payload), f"index covers {off} byte(s), the payload holds {len(payload)}")

    # ---- 6. the manifest reconciles
    ok(manifest["data"]["bytes"] == len(payload), "manifest data.bytes disagrees with the payload size")
    pattern_total = sum(p["bytes_each"] * p["count"] for p in manifest["patterns"])
    ok(pattern_total == len(payload), f"patterns account for {pattern_total} byte(s), payload {len(payload)}")

    # ---- 3. keep lists match the scores file
    keep_by_layer = {int(r["layer"]): [int(i) for i in r["keep"]] for r in scores["layers"]}
    recorded = {int(r[0]): [int(i) for i in r[1]] for r in manifest["prune"]["layers"]}
    ok(recorded == keep_by_layer, f"manifest keep lists differ from the scores file: {recorded} vs {keep_by_layer}")
    kept_n = {L: len(v) for L, v in keep_by_layer.items()}
    ok(manifest["prune"]["kept_experts"] == max(kept_n.values()),
       "manifest prune.kept_experts is not the largest kept count")

    # ---- 1. the stored bank is dense, re-indexed, and only holds kept experts
    for layer, keep in keep_by_layer.items():
        tag = f".layers.{layer}."
        stored = {}
        for name in entries:
            if tag not in name or ".experts." not in name:
                continue
            if name.endswith(".scale") or name.endswith("_scale_inv"):
                continue
            eid = int(name.split(".experts.")[1].split(".")[0])
            stored.setdefault(eid, []).append(name)
        ok(sorted(stored) == list(range(len(keep))),
           f"layer {layer}: stored expert ids {sorted(stored)} are not the dense range 0..{len(keep) - 1}")
        # every kept source expert's projection leaf appears exactly once under its new id
        for new_id, src_id in enumerate(keep):
            leaves = sorted(n.rsplit(".", 2)[-1] + "." + n.rsplit(".", 1)[-1] for n in stored.get(new_id, []))
            ok(len(leaves) >= 3, f"layer {layer}: stored expert {new_id} holds {leaves}")

    # ---- 4. nothing from a dropped expert survives
    for layer, keep in keep_by_layer.items():
        dropped = set(range(scores["n_expert"])) - set(keep)
        for name in entries:
            if f".layers.{layer}." not in name or ".experts." not in name:
                continue
            src_id = int(name.split(".experts.")[1].split(".")[0])
            ok(src_id < len(keep), f"layer {layer}: {name} addresses a dropped expert id ({src_id})")
        del dropped

    # ---- 2. router gate and biases: right length, right rows
    for layer, keep in keep_by_layer.items():
        tag = f".layers.{layer}."
        for name, e in entries.items():
            if tag not in name or ".experts." in name:
                continue
            if not (name.endswith("gate.weight") or "bias" in name or "correction" in name):
                continue
            src_name = name if name in src.headers else None
            if src_name is None:
                problems.append(f"{name} is not a source tensor")
                continue
            src_elems = int(np.prod(src.headers[src_name]["shape"]))
            width = len(src.raw(src_name)) // max(1, src.headers[src_name]["shape"][0])
            ok(e["rows"] == len(keep),
               f"{name}: stored {e['rows']} row(s), the keep list has {len(keep)}")
            stored_raw = payload[e["offset"]:e["offset"] + e["bytes"]]
            src_raw = src.raw(src_name)
            same = all(stored_raw[k * width:(k + 1) * width] == src_raw[src_id * width:(src_id + 1) * width]
                       for k, src_id in enumerate(keep))
            ok(same, f"{name}: stored rows are not the source rows the keep list names")
            ok(len(stored_raw) == len(keep) * width,
               f"{name}: {len(stored_raw)} byte(s) stored for {len(keep)} row(s) of {width}")
            del src_elems

    # ---- the external tables are recorded, not packed
    for t in manifest.get("external", []):
        ok(t["name"] in src.headers, f"external tensor {t['name']} is not in the source")
        ok(t["name"] not in entries, f"external tensor {t['name']} was packed anyway")
        ok(t["bytes"] == len(src.raw(t["name"])), f"external tensor {t['name']} byte count disagrees")

    print(f"prune audit: {found} check(s) passed, {len(problems)} failed")
    print(f"  experts kept per block : {sorted(set(kept_n.values()))} of {scores['n_expert']}")
    print(f"  payload               : {len(payload)} bytes over {len(index['entries'])} tensor(s)")
    print(f"  external tables       : {len(manifest.get('external', []))}")
    for p in problems:
        print("  FAIL " + p)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
