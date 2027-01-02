#!/usr/bin/env python3
"""Step 0.5: dtype+shape of every tensor of DeepSeek-V4.1-Flash-1214 -> real_schema.json.

Shards that the downloader marked "done" are read from local disk (header only). Every other shard is
fetched header-only over HTTP: Range bytes=0-7 (u64 header length N), then Range bytes=0-(8+N).
No payload bytes are ever requested. Public repo, no token is sent.
"""
import json, struct, sys, time, urllib.request, urllib.error, os

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
LOCAL = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
STATE = "/srv/dev-bulk/builds/vj-ds41-1214/w1-download/download_state.json"
OUT = sys.argv[1]
UA = {"User-Agent": "ds41-downloader/1.0"}

state = json.load(open(STATE))
REV = state["revision"]
done = {f["name"]: f for f in state["files"] if f["status"] == "done"}
idx = json.load(open(f"{LOCAL}/model.safetensors.index.json"))["weight_map"]
shards = sorted(set(idx.values()))
assert len(shards) == 48, len(shards)

def rng(name, a, b):
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise RuntimeError(f"expected 206, got {r.status} (server ignored Range)")
                data = r.read()
            if len(data) != b - a + 1:
                raise RuntimeError(f"short read {len(data)} != {b-a+1}")
            return data
        except (urllib.error.URLError, TimeoutError, RuntimeError, ConnectionError) as e:
            if attempt == 5: raise
            time.sleep(2 ** attempt)

def header_local(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))

def header_http(name):
    n = struct.unpack("<Q", rng(name, 0, 7))[0]
    assert 0 < n < 64 << 20, n
    blob = rng(name, 0, 8 + n)           # 8 + n + 1 bytes: prefix, header, one byte of payload
    return n, json.loads(blob[8:8 + n]), 9 + n

tensors, meta, http_bytes = {}, {}, 0
for sh in shards:
    if sh in done:
        n, h = header_local(f"{LOCAL}/{sh}"); src = "local"
    else:
        n, h, got = header_http(sh); src = "http-range"; http_bytes += 8 + got
    h.pop("__metadata__", None)
    meta[sh] = {"source": src, "header_len": n, "tensors": len(h)}
    for k, v in h.items():
        assert k not in tensors, k
        tensors[k] = {"dtype": v["dtype"], "shape": v["shape"], "shard": sh, "data_offsets": v["data_offsets"]}
    print(f"{sh} {src:10s} header={n:>8d} tensors={len(h)}", flush=True)

missing = set(idx) - set(tensors); extra = set(tensors) - set(idx)
wrong = [k for k in idx if k in tensors and tensors[k]["shard"] != idx[k]]
ok = len(tensors) == 96085 and not missing and not extra and not wrong
json.dump({"repo": REPO, "revision": REV, "n_tensors": len(tensors), "http_bytes_fetched": http_bytes,
           "shards": meta, "tensors": tensors}, open(OUT, "w"), separators=(",", ":"))
print(f"tensors={len(tensors)} missing_vs_index={len(missing)} extra={len(extra)} wrong_shard={len(wrong)} "
      f"http_bytes={http_bytes} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
