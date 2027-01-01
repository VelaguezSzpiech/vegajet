# SPDX-License-Identifier: AGPL-3.0-only
"""Pack only active, trained adapter rows. An adapter pack is NOT a model or launcher."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

REV = "5df689782af137ea79f0919e1dd082a6ef149378"
CONFIG = "a2854f1f52eb8028e4dd263016eb5f1c2ac5c8f8ddf6bc674e4ea4722dd14866"
INDEX = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
ALPHAS = "24cfbbc70b816b49034ecbe2e5788e317820ab88383d48393f90b7a3881b2550"
ACTIVE = dict(mk_nope_hi=(384,384), mk_rope_a_hi=(2,2,32), mk_rope_b_hi=(2,2,32),
              mv_hi=(512,512), dynq_w1=(16,192,128), dynq_w3=(16,192,128),
              dynq_w2=(16,128,384), dyno_w1=(16,512,128), dyno_wq=(16,192,128),
              dyno_w2=(16,128,256))


def checked(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name}: not the pinned Preview artifact")


def header(f):
    b = f.read(8)
    if len(b) != 8:
        raise ValueError("truncated safetensors prefix")
    n, = struct.unpack("<Q", b)
    if not 2 <= n <= (16 << 20):
        raise ValueError("bad safetensors header length")
    return json.loads(f.read(n)), 8 + n


def manifest(cfg, idx):
    c = cfg["text_config"]
    owners = {int(k):v for k,v in c["lastkv_consumer_to_donor"].items()}
    layers = {l for l,t in enumerate(c["layer_types"]) if t == "indexed_attention"}
    donors = c["lastkv_donor_layers"]
    if (len(donors) != 1 or layers != set(owners) | set(donors)
            or set(owners.values()) != set(donors) or set(owners) & set(donors)
            or not c["lastkv_keep_own_indexer"] or c["lastkv_use_prev_chunk_blend"]
            or c["lastkv_prev_chunk_mode"] != "sliding_1c"
            or not all(c[x] for x in ("lastkv_use_dyn_adapter","lastkv_use_kv_adapter",
                                       "lastkv_use_cross_head_dual_donor"))):
        raise ValueError("unsupported sharing topology or adapter mode")
    weights = idx["weight_map"]
    for l in layers:
        stem = f"model.language_model.layers.{l}.self_attn.indexer."
        if not all(stem + k in weights for k in ("index_qk_proj.weight","k_layernorm.weight","q_layernorm.weight")):
            raise ValueError(f"missing indexer at layer {l}")
    return {"schema":1,"checkpoint_revision":REV,"donor":donors[0],"consumers":sorted(owners),
            "index_owners":sorted(layers),"chunk":c["lastkv_chunk_size"],"sink":c["lastkv_sink_tokens"],
            "mtp_tensor_names":sum(k.startswith("mtp.") for k in weights),
            "active_adapter_sha256":ALPHAS, "runtime_supported":False}


def pack(src, out, *, verify_backbone=False):
    cfg, idx, alpha = [src / s for s in ("config.json","model.safetensors.index.json","lastkv_alphas.safetensors")]
    for p, sha in ((cfg,CONFIG),(idx,INDEX),(alpha,ALPHAS)):
        checked(p, sha)
    index = json.loads(idx.read_bytes())
    plan = manifest(json.loads(cfg.read_bytes()), index)
    if verify_backbone:
        hashes=json.loads(Path(__file__).with_name("shards.json").read_bytes())
        if set(index["weight_map"].values()) != set(hashes):
            raise ValueError("shard list mismatch")
        for name, sha in hashes.items():
            checked(src / name, sha)
    plan["backbone_shards_verified"] = verify_backbone
    # Exclusive publication. Never overwrite another experiment's artifact.
    out.parent.mkdir(parents=True, exist_ok=True)
    with alpha.open("rb") as f, tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        h, start = header(f)
        tensors, rows, end = {}, [], 0
        for row,layer in enumerate(plan["consumers"]):
            for name,shape in ACTIVE.items():
                t = h["blend_params." + name]
                n = math.prod(shape)*4
                lo, hi = t["data_offsets"]
                if t["dtype"] != "F32" or t["shape"] != [len(plan["consumers"]),*shape] or hi-lo != n*len(plan["consumers"]):
                    raise ValueError(f"{name}: incompatible adapter layout")
                tensors[f"layer.{layer}.{name}"] = {"dtype":"F32","shape":shape,"data_offsets":[end,end+n]}
                rows.append((start+lo+row*n, n)); end += n
        tensors["__metadata__"]={"vj.lastkv":json.dumps(plan,sort_keys=True)}
        raw=json.dumps(tensors,separators=(",",":")).encode()
        raw+=b" "*(-len(raw)%8)
        trial=Path(tmp)/"adapter.safetensors"
        with trial.open("xb") as g:
            g.write(struct.pack("<Q",len(raw))); g.write(raw)
            for off,n in rows:
                f.seek(off); block=f.read(n)
                if len(block)!=n:
                    raise ValueError("truncated adapter payload")
                g.write(block)
        os.link(trial,out)
    return plan


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("sidecar",type=Path)
    p.add_argument("--verify-backbone",action="store_true",help="also hash all 33 adapted backbone shards (113.65 GB)")
    a=p.parse_args()
    print(json.dumps(pack(a.checkpoint,a.sidecar,verify_backbone=a.verify_backbone),indent=2))
