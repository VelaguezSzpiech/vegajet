#!/usr/bin/env python3
"""Independent schema/byte verification of the built ds41-mini13 source checkpoint.

Reads the output safetensors headers directly (no import of build_mini13.py), and compares
against real_schema.json plus the exact ds41-mini13 topology from the brief. Also samples
real clone bytes against the downloaded donor shards.
"""
import json, os, struct, sys
from collections import defaultdict

WORK = "/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13"
OUT = "$MNT/h/LocalAI/ds41-mini13/source"
REAL = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
SCHEMA = json.load(open("/srv/dev-bulk/builds/vj-ds41-1214/real_schema.json"))["tensors"]
DTB = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}

# (target, schema donor, byte donor, n_experts, engram)
LAYERS = [(0,0,0,24,False),(1,1,1,24,True),(2,2,2,192,False),(3,3,3,24,False),
          (4,8,8,24,True),(5,9,9,24,False),(6,20,2,24,False),(7,21,3,24,False),
          (8,24,8,24,False),(9,25,3,24,False)]
ENGRAM_ROWS = 1024

def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), n

idx = json.load(open(f"{OUT}/model.safetensors.index.json"))["weight_map"]
hdrs, hlens = {}, {}
for sh in sorted(set(idx.values())):
    hdrs[sh], hlens[sh] = read_header(f"{OUT}/{sh}")
actual = {}
for name, sh in idx.items():
    if name not in hdrs[sh]:
        raise SystemExit(f"index names {name} in {sh} but header does not")
    actual[name] = hdrs[sh][name]

# expected tensor set, dtype and shape, derived from the real schema
expect = {}       # name -> (dtype, shape, donor_real_name or None, n_rows or None)
for tgt, sch, byte, ne, eng in LAYERS:
    sp, bp, tp = f"layers.{sch}.", f"layers.{byte}.", f"layers.{tgt}."
    for k in sorted(x for x in SCHEMA if x.startswith(sp) and ".experts." not in x):
        sfx = k[len(sp):]
        if sfx.startswith("engram."):
            continue
        e = SCHEMA[k]
        donor = f"{bp}{sfx}"
        rows = None
        shape = list(e["shape"])
        if sfx.startswith("ffn.gate."):
            rows, shape[0] = ne, ne
        if donor not in SCHEMA and rows is None:
            donors = [L for L in range(10) if f"layers.{L}.{sfx}" in SCHEMA]
            donor = f"layers.{donors[0]}.{sfx}"
        expect[tp + sfx] = (e["dtype"], shape, donor, rows)
    ex_sfx = sorted(k[len(f"{sp}ffn.experts.0."):] for k in SCHEMA
                    if k.startswith(f"{sp}ffn.experts.0."))
    for eid in range(ne):
        for sfx in ex_sfx:
            donor = f"{bp}ffn.experts.{eid}.{sfx}"
            if donor not in SCHEMA:
                donor = f"{sp}ffn.experts.{eid}.{sfx}"
            e = SCHEMA[donor]
            expect[f"{tp}ffn.experts.{eid}.{sfx}"] = (e["dtype"], list(e["shape"]), donor, None)
    if eng:
        ep = "layers.1.engram."
        for k in sorted(x for x in SCHEMA if x.startswith(ep)):
            sfx = k[len(ep):]
            e = SCHEMA[k]
            shp = list(e["shape"])
            donor = None
            if sfx in ("embed.weight", "embed.scale"):
                shp[0] = ENGRAM_ROWS
            expect[f"layers.{tgt}.engram.{sfx}"] = (e["dtype"], shp, donor, None)

l3_suffixes = {k[len("layers.3."):] for k in SCHEMA
               if k.startswith("layers.3.") and ".experts." not in k}
for i in range(3):
    pre = f"mtp.{i}."
    for k in sorted(x for x in SCHEMA if x.startswith(pre)):
        e = SCHEMA[k]
        sfx = k[len(pre):]
        rows = None
        shp = list(e["shape"])
        donor = None
        if ".experts." in k:
            donor = "layers.3." + sfx
        elif sfx in l3_suffixes:
            donor = "layers.3." + sfx
            if sfx.startswith("ffn.gate."):
                rows, shp[0] = 128, 128
        # mtp-only tensors (main_proj/main_norm/norm/markov_head/confidence_head) have no on-disk donor
        expect[k] = (e["dtype"], shp, donor, rows)

for k in ("embed.weight", "head.weight", "norm.weight", "image_start", "image_end", "image_newline"):
    e = SCHEMA[k]
    expect[k] = (e["dtype"], list(e["shape"]), ("embed.weight" if k == "head.weight" else
                 "layers.0.attn_norm.weight" if k == "norm.weight" else k), None)

errs = []
missing = sorted(set(expect) - set(actual))
extra = sorted(set(actual) - set(expect))
if missing: errs.append(f"missing {len(missing)} tensors: {missing[:5]}")
if extra: errs.append(f"extra {len(extra)} tensors: {extra[:5]}")
for n, (dt, shp, donor, rows) in expect.items():
    if n not in actual: continue
    a = actual[n]
    if a["dtype"] != dt or a["shape"] != shp:
        errs.append(f"schema {n}: got {a['dtype']} {a['shape']}, expected {dt} {shp}")

# shard completeness and no overlaps/gaps
coverage = {}
for sh, h in hdrs.items():
    ends = [v["data_offsets"][1] for k, v in h.items() if k != "__metadata__"]
    need = 8 + hlens[sh] + max(ends)
    sz = os.path.getsize(f"{OUT}/{sh}")
    if sz != need: errs.append(f"shard {sh}: size {sz} != {need}")
    for k, v in h.items():
        if k in coverage: errs.append(f"duplicate tensor {k}")
        coverage[k] = (sh, v["data_offsets"])

# every weight with a real scale companion resolves, and grid geometry is legal
pairs = 0
by_stem = defaultdict(dict)
for n in actual:
    if "." not in n: continue  # top-level scalar/token tensors such as image_start
    stem, suffix = n.rsplit(".", 1)
    by_stem[stem][suffix] = n
for stem, suf in by_stem.items():
    w = suf.get("weight")
    if not w or actual[w]["dtype"] not in ("F8_E4M3", "I8"):
        continue  # BF16/F32 weights have no scale companion in the real schema
    sc = suf.get("scale")
    if sc is None:
        errs.append(f"unresolved .scale pair for {w}")
        continue
    pairs += 1
    a, b = actual[w], actual[sc]
    if a["dtype"] == "I8":
        if b["dtype"] != "F8_E8M0" or b["shape"][0] != a["shape"][0] or b["shape"][1]*32 != 2*a["shape"][1]:
            errs.append(f"bad I8 packed-FP4 geometry for {w}: {a['shape']}/{b['shape']}")
    elif a["dtype"] == "F8_E4M3":
        if b["dtype"] != "F8_E8M0" or a["shape"][0] % b["shape"][0] or a["shape"][1] % b["shape"][1]:
            errs.append(f"bad FP8 block geometry for {w}: {a['shape']}/{b['shape']}")

# sample real clone bytes against the on-disk donors
rhandles = {}
def real_sample(name, n):
    e = SCHEMA[name]
    p = f"{REAL}/{e['shard']}"
    if p not in rhandles:
        f = open(p, "rb")
        hlen = struct.unpack("<Q", f.read(8))[0]
        rhandles[p] = (f, 8 + hlen)
    f, base = rhandles[p]
    f.seek(base + e["data_offsets"][0])
    return f.read(n)

sample_errs = []
checked = 0
for n, (dt, shp, donor, rows) in expect.items():
    if donor is None or n not in actual: continue
    v = actual[n]
    nb = min(4096, v["data_offsets"][1] - v["data_offsets"][0])
    sh = idx[n]
    with open(f"{OUT}/{sh}", "rb") as f:
        f.seek(8 + hlens[sh] + v["data_offsets"][0])
        got = f.read(nb)
    want = real_sample(donor, nb)  # row-sliced tensors keep the donor's leading rows verbatim
    if got[:len(want)] != want:
        sample_errs.append(n)
    checked += 1

cfg = json.load(open(f"{OUT}/config.json"))
tc = cfg["text_config"]
want_topology = {
    "num_hidden_layers": 10, "num_nextn_predict_layers": 3,
    "compress_ratios": [0,0,2,2,2,2,1,1,1,1,0,0,0],
    "kv_source_layer_ids": [2,4,6], "index_source_layer_ids": [2,4,6,8],
    "candidate_source_layer_id": 6, "engram_layer_ids": [1,4],
    "dspark_target_layer_ids": [7,8,9],
    "vocab_size": 129280, "hidden_size": 5120, "num_attention_heads": 64,
    "head_dim": 512, "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 1024,
    "o_groups": 8, "moe_intermediate_size": 2304, "hc_mult": 4,
    "index_n_heads": 32, "index_head_dim": 128, "sliding_window": 128,
}
for k, v in want_topology.items():
    if tc.get(k) != v: errs.append(f"config text_config.{k}={tc.get(k)!r}, expected {v!r}")

res = {
    "ok": not errs and not sample_errs,
    "n_tensors": len(actual), "n_expected": len(expect),
    "n_shards": len(hdrs), "scale_pairs": pairs,
    "real_clones_byte_sampled": checked,
    "real_clone_mismatches": sample_errs[:20],
    "errors": errs[:30],
    "source_bytes": sum(os.path.getsize(f"{OUT}/{s}") for s in hdrs),
}
json.dump(res, open(f"{WORK}/verification.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("errors", "real_clone_mismatches")}, indent=1))
if errs:
    print("ERRORS:", *errs[:30], sep="\n  ")
if sample_errs:
    print("BYTE MISMATCHES:", *sample_errs[:20], sep="\n  ")
sys.exit(0 if res["ok"] else 1)
