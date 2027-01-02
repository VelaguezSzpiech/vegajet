#!/usr/bin/env python3
"""Header-faithful, payload-free copy of the real checkpoint: for each shard write the REAL safetensors header
(re-fetched from real_schema.json offsets) and ftruncate to the real size (sparse, ~0 bytes on disk), so the
C++ reader opens it exactly like the real directory. Also copies the real index and config."""
import json, struct, sys, os, shutil
schema = json.load(open(sys.argv[1])); out = sys.argv[2]
L = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
os.makedirs(out, exist_ok=True)
by = {}
for k, v in schema["tensors"].items(): by.setdefault(v["shard"], {})[k] = v
for sh, ts in by.items():
    h = {k: {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": v["data_offsets"]} for k, v in ts.items()}
    hb = json.dumps(h, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    size = 8 + len(hb) + max(v["data_offsets"][1] for v in ts.values())
    with open(f"{out}/{sh}", "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb); f.truncate(size)
for n in ("model.safetensors.index.json", "config.json"): shutil.copy(f"{L}/{n}", out)
print(len(by), "shards")
