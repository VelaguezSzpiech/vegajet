#!/usr/bin/env python3
"""Build Opus's ds41-mini13 Real-Width 13-Block Dress-Rehearsal Checkpoint.

CPU-only. No GPU, no /dev/kfd, no gpuq, no rocm-smi, no edits to live trees.

Reads:
  /srv/dev-bulk/builds/vj-ds41-1214/real_schema.json          (exact 1214 tensor schema)
  $MNT/e/models-test/deepseek-v4.1-flash-1214/                 (real downloaded shards 02-12)
Writes:
  $MNT/h/LocalAI/ds41-mini13/source/                           (safetensors + index + config)
  $WORK/provenance.json                                        (per-tensor provenance summary)

Design (OPUS_PLAN_AUDIT.md 2.1 / 2.2 / Step 1'.3):
  10 backbone layers + 3 DSpark stages, real widths everywhere, depth and expert count only shrink.
  Every tensor name/dtype/shape follows real_schema.json. Expert ids are dense from 0.
  A layer whose real shard is not downloaded clones bytes of an on-disk layer with the same role.
  Only tensors with no on-disk role donor (mtp-only heads / projections, engram, final norm) are
  synthetic, and those are recorded in provenance.json.
"""
import json
import os
import re
import struct
import sys
import hashlib
from collections import defaultdict

import numpy as np

WORK = "/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13"
SCHEMA_PATH = "/srv/dev-bulk/builds/vj-ds41-1214/real_schema.json"
REAL_ROOT = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
OUT = "$MNT/h/LocalAI/ds41-mini13/source"
CHUNK = 32 << 20

schema_doc = json.load(open(SCHEMA_PATH))
SCHEMA = schema_doc["tensors"]
SHARD_HLEN = schema_doc["shards"]
DTYPE_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}

# target layer -> (schema donor real layer, byte donor real layer, n_experts, engram)
LAYERS = [
    (0, 0, 0, 24, False),   # r0 window-only
    (1, 1, 1, 24, True),    # r0 window-only + engram
    (2, 2, 2, 192, False),  # r2 kv+index source, 192 experts selects r3k6 router
    (3, 3, 3, 24, False),   # r2 non-source
    (4, 8, 8, 24, True),    # r2 source handoff + engram on a kv-source
    (5, 9, 9, 24, False),   # r2 non-source, reads L4's cache
    (6, 20, 2, 24, False),  # r1 kv+index+candidate source (real L20 schema, L2 bytes)
    (7, 21, 3, 24, False),  # r1 non-source
    (8, 24, 8, 24, False),  # r1 index-only, no compressor, no indexer k/wk
    (9, 25, 3, 24, False),  # r1 non-source, split producer (L8 index, L6 kv)
]
MTPS = [(0, 128), (1, 128), (2, 128)]  # all 128 -> r2k3 router variant
ENGRAM_LAYERS = [1, 4]
ENGRAM_SCHEMA_LAYER = 1
ENGRAM_EMBED_ROWS = 1024  # documented deviation: real is 384,006,168 rows (shard 47, ~98 GB)

COMPRESS_RATIOS = [0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0]
KV_SOURCES = [2, 4, 6]
INDEX_SOURCES = [2, 4, 6, 8]
CANDIDATE_SOURCE = 6
DSPARK_TARGETS = [7, 8, 9]

CLASS_BY_LAYER = {
    0: "window-only", 1: "window-only+engram",
    2: "ratio-2 kv+index source", 3: "ratio-2 non-source",
    4: "ratio-2 source handoff+engram", 5: "ratio-2 non-source (handoff consumer)",
    6: "ratio-1 kv+index+candidate source", 7: "ratio-1 non-source",
    8: "ratio-1 index-only (candidate-masked)", 9: "ratio-1 non-source (split producer consumer)",
    10: "DSpark mtp.0 (main_proj+main_norm)", 11: "DSpark mtp.1 (plain)",
    12: "DSpark mtp.2 (norm+markov_head+confidence_head)",
}


class RealReader:
    def __init__(self):
        self.fds = {}
        self.hlen = {}

    def _fd(self, shard):
        if shard not in self.fds:
            path = os.path.join(REAL_ROOT, shard)
            with open(path, "rb") as f:
                self.hlen[shard] = struct.unpack("<Q", f.read(8))[0]
            if self.hlen[shard] % 8:
                raise RuntimeError(f"bad safetensors header length in {shard}")
            self.fds[shard] = os.open(path, os.O_RDONLY)
        return self.fds[shard]

    def copy_into(self, name, write, n_rows=None, mirror=None):
        e = SCHEMA[mirror or name]
        fd = self._fd(e["shard"])
        lo, hi = e["data_offsets"]
        base = 8 + self.hlen[e["shard"]] + lo
        total = hi - lo
        if n_rows is not None:
            row = total // e["shape"][0]
            total = row * n_rows
        left = total
        pos = base
        while left:
            got = os.pread(fd, min(CHUNK, left), pos)
            if not got:
                raise RuntimeError(f"short read on {name}")
            write(got)
            left -= len(got)
            pos += len(got)
        return total

    def raw(self, name, limit=None):
        e = SCHEMA[name]
        fd = self._fd(e["shard"])
        lo, hi = e["data_offsets"]
        n = hi - lo if limit is None else min(limit, hi - lo)
        return os.pread(fd, n, 8 + self.hlen[e["shard"]] + lo)


def rng_for(name):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))


def synth_chunk(kind, n, rng):
    if kind == "bf16":
        x = (rng.standard_normal(n, dtype=np.float32) * 0.02).view(np.uint32)
        return (x >> 16).astype(np.uint16).tobytes()
    if kind == "f32":
        return (rng.standard_normal(n, dtype=np.float32) * 0.02).tobytes()
    if kind == "fp8":
        return rng.integers(0x20, 0x7F, size=n, dtype=np.uint8).tobytes()
    if kind == "e8m0":
        return rng.integers(118, 136, size=n, dtype=np.uint8).tobytes()
    if kind == "i8":
        return rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
    raise RuntimeError(kind)


def synth_into(name, dtype, shape, write):
    n = int(np.prod(shape))
    rng = rng_for(name)
    kind = {"BF16": "bf16", "F32": "f32", "F8_E4M3": "fp8", "F8_E8M0": "e8m0", "I8": "i8"}[dtype]
    left = n
    while left:
        k = min(CHUNK, left)
        write(synth_chunk(kind, k, rng))
        left -= k
    return n * DTYPE_BYTES[dtype]


def suffix(name, prefix):
    assert name.startswith(prefix), (name, prefix)
    return name[len(prefix):]


def nonexpert_keys(prefix):
    return sorted(k for k in SCHEMA if k.startswith(prefix) and ".experts." not in k)


def expert_keys(prefix, expert_id):
    p = f"{prefix}ffn.experts.{expert_id}."
    return sorted(k for k in SCHEMA if k.startswith(p))


def on_disk_layers_with(sfx):
    return [L for L in range(10) if f"layers.{L}.{sfx}" in SCHEMA]


# ---- assemble tensor specs -------------------------------------------------------------------------
# spec = (dtype, shape, kind, payload) where kind is real/synth/real-row and payload is
#        (real_name, n_rows) or (dtype, shape) for synth.
reader = RealReader()
specs = {}
prov = {}

real_ondisk = set(range(10))

for tgt, sch_L, byte_L, n_exp, has_engram in LAYERS:
    sch_pre = f"layers.{sch_L}."
    byte_pre = f"layers.{byte_L}."
    tgt_pre = f"layers.{tgt}."
    for k in nonexpert_keys(sch_pre):
        sfx = suffix(k, sch_pre)
        if sfx.startswith("engram."):
            continue  # engram lives in undownloaded shards 47/48; built explicitly below
        name = tgt_pre + sfx
        src = f"layers.{byte_L}.{sfx}"
        n_rows = None
        if src not in SCHEMA:
            donors = on_disk_layers_with(sfx)
            if not donors:
                raise RuntimeError(f"no on-disk donor for {name} (sfx {sfx})")
            src = f"layers.{donors[0]}.{sfx}"
        e = SCHEMA[k]
        # gate tensors are indexed by expert id: slice to the target's dense expert count
        if sfx.startswith("ffn.gate."):
            n_rows = n_exp
        shape = list(e["shape"])
        if n_rows is not None:
            shape[0] = n_rows
        specs[name] = (e["dtype"], shape, "real-row" if n_rows is not None else "real", (src, n_rows))
        prov[name] = {"class": CLASS_BY_LAYER[tgt], "origin": "real", "source": src,
                      "note": "row-sliced to expert count" if n_rows is not None else ""}
    for eid in range(n_exp):
        for k in expert_keys(byte_pre, eid):
            sfx = suffix(k, byte_pre)  # ffn.experts.<id>.wN[.scale]
            src = f"{byte_pre}{sfx}"
            if src not in SCHEMA:
                raise RuntimeError(f"missing expert donor {src}")
            name = tgt_pre + sfx  # sfx is ffn.experts.<eid>.wN[.scale]
            e = SCHEMA[src]
            specs[name] = (e["dtype"], list(e["shape"]), "real", (src, None))
            prov[name] = {"class": CLASS_BY_LAYER[tgt], "origin": "real", "source": src, "note": "expert clone"}
    if has_engram:
        ep = f"layers.{ENGRAM_SCHEMA_LAYER}.engram."
        for k in sorted(x for x in SCHEMA if x.startswith(ep)):
            sfx = suffix(k, ep)
            name = f"layers.{tgt}.engram.{sfx}"
            e = SCHEMA[k]
            shape = list(e["shape"])
            note = ""
            if sfx == "embed.weight":
                shape = [ENGRAM_EMBED_ROWS, shape[1]]
                note = f"synthetic {ENGRAM_EMBED_ROWS}-row split embed (real {e['shape'][0]} rows not downloaded)"
            elif sfx == "embed.scale":
                shape = [ENGRAM_EMBED_ROWS, shape[1]]
                note = f"synthetic {ENGRAM_EMBED_ROWS}-row split scale"
            else:
                note = "synthetic: engram shard 47/48 not downloaded"
            specs[name] = (e["dtype"], shape, "synth", (e["dtype"], shape))
            prov[name] = {"class": CLASS_BY_LAYER[tgt], "origin": "synthetic", "source": None, "note": note}

for stage, n_exp in MTPS:
    pre = f"mtp.{stage}."
    sch_pre = "layers.3."  # real L3 is a non-source layer: exactly mtp.1's tensor set
    byte_pre = "layers.3."
    for k in nonexpert_keys(sch_pre):
        sfx = suffix(k, sch_pre)
        name = pre + sfx
        src = byte_pre + sfx
        if src not in SCHEMA:
            raise RuntimeError(f"missing mtp donor {src}")
        e = SCHEMA[src]
        shape = list(e["shape"])
        if sfx.startswith("ffn.gate."):
            shape[0] = n_exp
            spec = (e["dtype"], shape, "real-row", (src, n_exp))
            note = "row-sliced gate from real L3"
        else:
            spec = (e["dtype"], shape, "real", (src, None))
            note = "real L3 byte clone (mtp shard not downloaded)"
        specs[name] = spec
        prov[name] = {"class": CLASS_BY_LAYER[10 + stage], "origin": "real", "source": src, "note": note}
    for eid in range(n_exp):
        for k in expert_keys(byte_pre, eid):
            src = k
            sfx = suffix(k, byte_pre)  # ffn.experts.<id>.wN[.scale]
            name = pre + sfx  # sfx is ffn.experts.<eid>.wN[.scale]
            e = SCHEMA[src]
            specs[name] = (e["dtype"], list(e["shape"]), "real", (src, None))
            prov[name] = {"class": CLASS_BY_LAYER[10 + stage], "origin": "real", "source": src,
                          "note": "expert clone from real L3"}
    # mtp-specific tensors with no on-disk role donor: exact shape/dtype from real_schema.json
    for k in sorted(x for x in SCHEMA if x.startswith(pre) and ".experts." not in x and x[len(pre):] not in {
            suffix(x2, sch_pre) for x2 in nonexpert_keys(sch_pre)}):
        e = SCHEMA[k]
        specs[k] = (e["dtype"], list(e["shape"]), "synth", (e["dtype"], e["shape"]))
        prov[k] = {"class": CLASS_BY_LAYER[10 + stage], "origin": "synthetic", "source": None,
                   "note": "no on-disk role donor (mtp shard not downloaded)"}

# top-level tensors
specs["embed.weight"] = ("BF16", [129280, 5120], "real", ("embed.weight", None))
prov["embed.weight"] = {"class": "embedding", "origin": "real", "source": "embed.weight", "note": "real shard 02"}
for k in ["image_start", "image_end", "image_newline"]:
    specs[k] = (SCHEMA[k]["dtype"], list(SCHEMA[k]["shape"]), "real", (k, None))
    prov[k] = {"class": "vision tokens", "origin": "real", "source": k, "note": "real shard 02"}
specs["norm.weight"] = ("BF16", [5120], "real", ("layers.0.attn_norm.weight", None))
prov["norm.weight"] = {"class": "final norm", "origin": "real", "source": "layers.0.attn_norm.weight",
                       "note": "real shard 43 not downloaded; role clone with exact shape"}
specs["head.weight"] = ("BF16", [129280, 5120], "real", ("embed.weight", None))
prov["head.weight"] = {"class": "lm head", "origin": "real", "source": "embed.weight",
                        "note": "real shard 43 not downloaded; real embed bytes as placeholder, exact shape"}

# ---- shard layout ----------------------------------------------------------------------------------
groups = [
    ("model-00001-of-00009.safetensors", ["embed.weight", "image_end", "image_newline", "image_start", "norm.weight"]),
    ("model-00002-of-00009.safetensors", sorted(k for k in specs if k.startswith(("layers.0.", "layers.1.")))),
    ("model-00003-of-00009.safetensors", sorted(k for k in specs if k.startswith("layers.2."))),
    ("model-00004-of-00009.safetensors", sorted(k for k in specs if k.startswith(("layers.3.", "layers.4.", "layers.5.")))),
    ("model-00005-of-00009.safetensors", sorted(k for k in specs if k.startswith(("layers.6.", "layers.7.", "layers.8.", "layers.9.")))),
    ("model-00006-of-00009.safetensors", sorted(k for k in specs if k.startswith("mtp.0."))),
    ("model-00007-of-00009.safetensors", sorted(k for k in specs if k.startswith("mtp.1."))),
    ("model-00008-of-00009.safetensors", sorted(k for k in specs if k.startswith("mtp.2."))),
    ("model-00009-of-00009.safetensors", ["head.weight"]),
]
seen = set()
for sh, names in groups:
    for n in names:
        assert n in specs, n
        assert n not in seen, n
        seen.add(n)
assert seen == set(specs), (len(seen), len(specs))


def nbytes(dtype, shape):
    return int(np.prod(shape)) * DTYPE_BYTES[dtype]


if "--check" in sys.argv:
    by_kind = defaultdict(int)
    for n, (dt, sh, kind, _) in specs.items():
        by_kind[kind] += 1
    print("spec check:", len(specs), "tensors", dict(by_kind),
          sum(nbytes(*specs[n][:2]) for n in specs), "bytes")
    for n in sorted(specs):
        if n.startswith(("layers.2.ffn.gate", "layers.1.engram", "mtp.0.main", "mtp.2.markov")):
            print(" ", n, specs[n][0], specs[n][1], specs[n][2])
    sys.exit(0)

os.makedirs(OUT, exist_ok=True)
weight_map = {}
sizes = {}
for sh, names in groups:
    header = {}
    off = 0
    for name in names:
        dtype, shape, _, _ = specs[name]
        nb = nbytes(dtype, shape)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    path = os.path.join(OUT, sh)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for name in names:
            dtype, shape, kind, payload = specs[name]
            nb = nbytes(dtype, shape)
            before = f.tell()
            if kind == "real":
                written = reader.copy_into(payload[0], f.write)
            elif kind == "real-row":
                written = reader.copy_into(payload[0], f.write, n_rows=payload[1])
            else:
                written = synth_into(name, payload[0], payload[1], f.write)
            if written != nb or f.tell() - before != nb:
                raise RuntimeError(f"{name}: wrote {written}/{nb} bytes")
            weight_map[name] = sh
    sizes[sh] = os.path.getsize(path)
    print(f"wrote {sh}: {len(names)} tensors, {sizes[sh]:,} bytes", flush=True)

with open(os.path.join(OUT, "model.safetensors.index.json"), "w") as f:
    json.dump({"metadata": {"total_size": sum(nbytes(*specs[n][:2]) for n in specs)},
               "weight_map": dict(sorted(weight_map.items()))}, f, indent=1)

# config: real topology, real widths, mini13 depth/routing; keep the real revision and quant config.
cfg = json.load(open(os.path.join(REAL_ROOT, "config.json")))
tc = cfg["text_config"]
tc.update({
    "num_hidden_layers": 10,
    "num_nextn_predict_layers": 3,
    "compress_ratios": COMPRESS_RATIOS,
    "kv_source_layer_ids": KV_SOURCES,
    "index_source_layer_ids": INDEX_SOURCES,
    "candidate_source_layer_id": CANDIDATE_SOURCE,
    "engram_layer_ids": ENGRAM_LAYERS,
    "engram_num_embeddings": [ENGRAM_EMBED_ROWS, ENGRAM_EMBED_ROWS],
    "dspark_target_layer_ids": DSPARK_TARGETS,
    "n_routed_experts": 24,            # majority; layer 2 carries 192 (documented in mini13 sidecar)
    "n_shared_experts": 1,
    "num_experts_per_tok": 6,
    "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3,
})
cfg.update({
    "num_hidden_layers": 10,
    "n_routed_experts": 24,
    "num_experts_per_tok": 6,
    "hidden_size": 5120,
    "num_attention_heads": 64,
    "vocab_size": 129280,
    "mini13": {
        "description": "Opus ds41-mini13 real-width 10 backbone + 3 DSpark dress-rehearsal checkpoint",
        "block_classes": CLASS_BY_LAYER,
        "expert_counts": {str(i): next(e for t, _, _, e, _ in LAYERS if t == i) for i in range(10)},
        "dspark_expert_counts": {f"mtp.{i}": n for i, n in MTPS},
        "rationale": "24 experts => r1k6; layer 2 has 192 source / 160 kept => r3k6; mtp 128 => r2k3",
        "engram_embed_rows": ENGRAM_EMBED_ROWS,
        "donors": {str(t): {"schema_layer": s, "byte_layer": b} for t, s, b, _, _ in LAYERS},
        "dedicated_synthetic": "engram embed/scale/q/k/wkv, mtp-only main_proj/main_norm/norm/markov_head/confidence_head",
        "head_placeholder": "embed.weight bytes from real shard 02 (shard 43 not downloaded)",
    },
})
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)
for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    src = os.path.join(REAL_ROOT, n)
    if os.path.exists(src):
        with open(src, "rb") as fi, open(os.path.join(OUT, n), "wb") as fo:
            fo.write(fi.read())

# ---- provenance + summary -------------------------------------------------------------------------
summary = {
    "source_dir": OUT,
    "n_tensors": len(specs),
    "source_bytes": sum(nbytes(*specs[n][:2]) for n in specs),
    "shards": sizes,
    "real_bytes": sum(nbytes(*specs[n][:2]) for n, s in prov.items() if s["origin"] == "real"),
    "synthetic_bytes": sum(nbytes(*specs[n][:2]) for n, s in prov.items() if s["origin"] == "synthetic"),
    "expert_counts": {f"layers.{t}": next(e for x, _, _, e, _ in LAYERS if x == t) for t, *_ in LAYERS},
    "dspark_experts": {f"mtp.{i}": n for i, n in MTPS},
    "provenance": prov,
}
with open(os.path.join(WORK, "provenance.json"), "w") as f:
    json.dump(summary, f, indent=1, sort_keys=True)
print(f"TOTAL tensors={len(specs)} bytes={summary['source_bytes']:,} "
      f"real={summary['real_bytes']:,} synth={summary['synthetic_bytes']:,}", flush=True)
