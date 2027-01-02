#!/usr/bin/env python3
"""Independent audit of the produced vjpack manifest/index/logs (CPU, read-only).

The payload index is the binary VJIDX001 format written by vjpack_manifest.cpp:
magic[8], u32 version, u64 n_entries, u64 data_bytes, then per entry
u32 name_len, name, u64 offset/bytes/rows/cols, u32 group/format/disk_type/flags.
"""
import json, os, re, struct

WORK = "/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13"
PACK = "$MNT/h/LocalAI/ds41-mini13/pack-b-w4"
man = json.load(open(f"{PACK}/pack.json"))
buf = open(f"{PACK}/pack.idx", "rb").read()
errs = []
checks = {}

def chk(name, ok, detail):
    checks[name] = {"ok": bool(ok), "detail": detail}
    if not ok: errs.append(f"{name}: {detail}")

def parse_index(b):
    if b[:8] != b"VJIDX001": raise ValueError("bad pack.idx magic")
    at = 8
    def u32():
        nonlocal at
        v = struct.unpack_from("<I", b, at)[0]; at += 4; return v
    def u64():
        nonlocal at
        v = struct.unpack_from("<Q", b, at)[0]; at += 8; return v
    version, n, data_bytes = u32(), u64(), u64()
    if version != 1: raise ValueError(f"pack.idx version {version}")
    out = []
    for _ in range(n):
        ln = u32()
        name = b[at:at+ln].decode("utf-8"); at += ln
        off, nbytes, rows, cols = u64(), u64(), u64(), u64()
        group, fmt, disk_type, flags = u32(), u32(), u32(), u32()
        out.append({"name": name, "offset": off, "bytes": nbytes, "rows": rows, "cols": cols,
                    "group": group, "format": fmt, "disk_type": disk_type,
                    "drafter": bool(flags & 1), "converted": bool(flags & 2)})
    if at != len(b): raise ValueError(f"{len(b)-at} trailing bytes in pack.idx")
    return {"version": version, "data_bytes": data_bytes, "entries": out}

idx = parse_index(buf)
entries = idx["entries"]

# rc of every gate invocation
for log in ("scale_audit", "pack_write", "pack_index", "pack_verify_index", "pack_verify"):
    txt = open(f"{WORK}/{log}.log", errors="replace").read()
    m = re.search(r"rc=(\d+)", txt)
    chk(f"rc_{log}", m and m.group(1) == "0", m.group(1) if m else "no rc line")

# no unresolved scale pairs in either the audit or the pack logs
all_logs = "".join(open(f"{WORK}/{n}.log", errors="replace").read() for n in
                   ("scale_audit", "pack_write", "pack_index", "pack_verify_index", "pack_verify"))
sa = open(f"{WORK}/scale_audit.log", errors="replace").read()
m = re.search(r"unresolved=(\d+)", sa)
chk("unresolved_scales", m and m.group(1) == "0", m.group(1) if m else "no unresolved= field")
scale_noise = all_logs.replace("0 FP8/FP4 tensors left verbatim (no companion)", "")
chk("no_scale_error_text", "unresolved .scale" not in all_logs and "no companion" not in scale_noise,
    "clean" if "unresolved .scale" not in all_logs and "no companion" not in scale_noise else "scale error text found")

# manifest arithmetic
data_bytes = man["data"]["bytes"]
shard_bytes = sum(os.path.getsize(f"{PACK}/{s}") for s in man["data"]["shards"])
chk("shard_bytes", shard_bytes == data_bytes, f"{shard_bytes} vs {data_bytes}")
fmt_bytes = sum(f["bytes"] for f in man["formats"])
chk("format_bytes", fmt_bytes == data_bytes, f"{fmt_bytes} vs {data_bytes}")
pat_bytes = sum(p["count"] * p["bytes_each"] for p in man["patterns"])
chk("pattern_bytes", pat_bytes == data_bytes, f"{pat_bytes} vs {data_bytes}")
pat_count = sum(p["count"] for p in man["patterns"])
chk("index_count", len(entries) == pat_count, f"index={len(entries)} patterns={pat_count}")
chk("index_bytes", idx["data_bytes"] == data_bytes, f"{idx['data_bytes']} vs {data_bytes}")
chk("offsets_contiguous", all(e["offset"] == sum(x["bytes"] for x in entries[:i])
                              for i, e in enumerate(entries)), "every offset equals prefix byte sum")
chk("index_bounds", all(0 < e["bytes"] and e["offset"] + e["bytes"] <= data_bytes for e in entries),
    "all entries lie inside the payload")
chk("source_tensors", man["source"]["tensors"] == 5193, str(man["source"]["tensors"]))

# expert pruning: 160/192 on layer 2, 10/24 elsewhere, mtp untouched
pr = man["prune"]
chk("prune_counts", pr["src_experts"] == 192 and pr["kept_experts"] == 160,
    f"{pr['src_experts']}/{pr['kept_experts']}")
by_layer = {int(l): len(ids) for l, ids in pr["layers"]}
chk("prune_layers", by_layer == {**{i: 10 for i in range(10) if i != 2}, 2: 160},
    str(sorted(by_layer.items())))
drafter = sum(1 for e in entries if e["drafter"])
chk("drafter_tensors", drafter > 0, f"{drafter} drafter tensors in index")

res = {"ok": not errs, "checks": checks, "errors": errs,
       "data_bytes": data_bytes, "index_entries": len(entries),
       "patterns": len(man["patterns"]), "formats": len(man["formats"]),
       "drafter_tensors": drafter}
json.dump(res, open(f"{WORK}/pack_manifest_audit.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "checks"}, indent=1))
for k, v in checks.items():
    print(("PASS " if v["ok"] else "FAIL ") + k + ": " + str(v["detail"]))
raise SystemExit(0 if res["ok"] else 1)
