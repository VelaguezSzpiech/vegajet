#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""w33: the expert-prune rule must not truncate non-expert tensors.

A block that owns 24 experts also owns 24-float vectors that are NOT expert-indexed: the mHC mix bias
`hc_attn_base` / `hc_ffn_base` is [(2 + hc_mult) * hc_mult] = [24]. The old rule row-sliced ANY 1-D tensor whose extent equalled the
block's expert count, so a prune to 10 experts cut both to 10 floats (the 18 `source_overrides` of pack-b-w4). Router-side vectors
(`ffn.gate.bias`) must still follow the pruned bank.

usage: test_hc_base_no_truncate.py <vj_fp8_pack>
"""
import json, os, struct, subprocess, sys, tempfile

tool = sys.argv[1]
N_EXP, KEEP, HC = 24, 10, 24


def write_checkpoint(d):
    t = {}
    for e in range(N_EXP):
        p = "layers.0.ffn.experts.%d.w1" % e
        t[p + ".weight"] = ("I8", [4, 32], bytes(128))
        t[p + ".scale"] = ("F8_E8M0", [4, 2], bytes([127] * 8))
    t["layers.0.ffn.gate.weight"] = ("F32", [N_EXP, 8], struct.pack("<%df" % (N_EXP * 8), *[float(i) for i in range(N_EXP * 8)]))
    t["layers.0.ffn.gate.bias"] = ("F32", [N_EXP], struct.pack("<%df" % N_EXP, *[100.0 + i for i in range(N_EXP)]))
    t["layers.0.hc_attn_base"] = ("F32", [HC], struct.pack("<%df" % HC, *[float(i) for i in range(HC)]))
    t["layers.0.hc_ffn_base"] = ("F32", [HC], struct.pack("<%df" % HC, *[i + 0.5 for i in range(HC)]))
    # MTP banks have their own source ids and full router rows. Identical FP4 codes:
    # only a scale-aware ranking finds the winning expert in each block.
    for block in range(2):
        prefix = f"mtp.{block}.ffn."
        for e in range(4):
            p = prefix + f"experts.{e}.w1"
            t[p + ".weight"] = ("I8", [4, 32], bytes([0x22] * 128))
            t[p + ".scale"] = ("F8_E8M0", [4, 2], bytes([128 if e == block + 2 else 127] * 8))
        t[prefix + "gate.weight"] = ("F32", [4, 8], bytes(128))
        for leaf in ("bias", "bias_vl"):
            t[prefix + "gate." + leaf] = ("F32", [4], bytes(16))
    hdr, blobs, off = {}, [], 0
    for n, (dt, sh, raw) in t.items():
        hdr[n] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    os.makedirs(d)
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    json.dump({"architectures": ["X"], "model_type": "x", "hidden_size": 64, "num_hidden_layers": 1, "n_routed_experts": N_EXP},
              open(os.path.join(d, "config.json"), "w"))


with tempfile.TemporaryDirectory() as td:
    src, out = os.path.join(td, "src"), os.path.join(td, "out")
    write_checkpoint(src)
    r = subprocess.run([tool, src, "--recipe", "b", "--out", out, "--keep-experts", str(KEEP)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    man = json.load(open(os.path.join(out, "pack.json")))
    assert man["prune"]["src_experts"] == N_EXP and man["prune"]["kept_experts"] == KEEP, man["prune"]
    pat = {p["pattern"].split(".")[-1]: p for p in man["patterns"] if p["pattern"].startswith("layers.")}
    for leaf in ("hc_attn_base", "hc_ffn_base"):                      # non-expert: every one of the 24 floats survives
        p = pat[leaf]
        assert p["rows"] == HC and p["bytes_each"] == 4 * HC and p["format"] == "verbatim", (leaf, p)
    assert pat["bias"]["rows"] == KEEP and pat["bias"]["format"] == "slice", pat["bias"]     # router bias follows the bank
    assert pat["weight"] is not None
    gate = [p for p in man["patterns"] if p["pattern"].endswith("ffn.gate.weight")][0]
    assert gate["rows"] == KEEP and gate["format"] == "slice", gate
    # the stored index agrees with the manifest
    r = subprocess.run([tool, src, "--recipe", "b", "--out", out, "--keep-experts", str(KEEP), "--write-index"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    idx = open(os.path.join(out, "pack.idx"), "rb").read()
    assert idx.startswith(b"VJIDX001") and b"layers.0.hc_attn_base" in idx and b"layers.0.hc_ffn_base" in idx
    args = [tool, src, "--recipe", "b", "--keep-experts", str(KEEP), "--mtp-keep-experts", "2"]
    small = os.path.join(td, "small")
    for extra in ([], ["--write-index"], ["--verify-index"]):
        subprocess.run(args + ["--out", small] + extra, check=True, capture_output=True)
    pruned = json.load(open(os.path.join(small, "pack.json")))
    assert pruned["prune"] == man["prune"]
    gates = [p for p in pruned["patterns"] if p["pattern"].startswith("mtp.N.ffn.gate.")]
    assert len(gates) == 3 and all(p["rows"] == 4 and p["format"] == "verbatim" for p in gates)
    compact = open(os.path.join(small, "pack.idx"), "rb").read()
    for block in range(2):
        for e in range(4):
            name = f"mtp.{block}.ffn.experts.{e}.w1.weight".encode()
            assert name in idx  # omitted option keeps all, independent of backbone
            assert (name in compact) == (e in (0, block + 2))  # tie goes to lowest id
    plan = subprocess.check_output(args + ["--plan-only"], text=True)
    assert f"/ {pruned['data']['bytes']} B" in plan
    for invalid in ("-1", "2x", "5"):
        assert subprocess.run(args[:-1] + [invalid, "--plan-only"], capture_output=True).returncode > 0
print("test_hc_base_no_truncate: ok")
