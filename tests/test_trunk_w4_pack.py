#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vj_fp8_pack --trunk-w4 end to end on a generated structural twin (CPU only, no model, no device).

usage: test_trunk_w4_pack.py <vj_fp8_pack> <vj_tiny_struct_gen.py>
Checks: the mixed-precision trunk stores fewer bytes than the verbatim trunk by exactly the ledger's amount, the
roles land in the intended formats (W4 / block-FP8 / verbatim), the index audit and the pack verification pass,
and the weight-only fidelity of the W4 and FP8 roles is above a floor.
"""
import json, os, re, subprocess, sys, tempfile

pack, gen = sys.argv[1], sys.argv[2]
try:
    import numpy  # noqa: F401  (the twin generator needs it)
except ImportError:
    print("SKIP: numpy is not available to this interpreter")
    sys.exit(77)
SPEC = {"arch": "twin", "seed": 11, "shards": 2, "hidden": 256, "layers": 2, "moe_inter": 128, "experts": 12,
        "experts_per_tok": 4, "shared_experts": 1, "vocab": 512, "q_lora": 64, "kv_lora": 64,
        "attn": {"heads": 8, "kv_heads": 1, "qk_nope": 32, "qk_rope": 16, "v_head": 32, "o_groups": 2},
        "mla_roles": {"o_lora": 32},
        "router": {"scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc", "norm_topk_prob": True,
                   "routed_scaling_factor": 1.5, "rms_norm_eps": 1e-20},
        "trunk_quant": {"codes": "F8_E4M3", "scale": "F32", "block": [32, 32]},
        "expert_quant": {"codes": "F4_E2M1", "scale": "F8_E8M0", "block": [1, 32]}}

def run(args, ok=True):
    r = subprocess.run(args, capture_output=True, text=True)
    if ok and r.returncode != 0:
        sys.exit("FAIL rc=%d: %s\n%s%s" % (r.returncode, " ".join(args), r.stdout[-2000:], r.stderr[-2000:]))
    return r.stdout

with tempfile.TemporaryDirectory() as td:
    spec = os.path.join(td, "spec.json"); twin = os.path.join(td, "twin")
    json.dump(SPEC, open(spec, "w"))
    run([sys.executable, gen, "--spec", spec, "--out", twin])
    stored = {}
    for mode, flags in (("base", []), ("w4", ["--trunk-w4"])):
        out = os.path.join(td, mode)
        common = [pack, twin, "--recipe", "b", "--out", out] + flags
        log = run(common + ["--metrics", "full", "--stride", "1"])
        run(common + ["--write-index"]); run(common + ["--verify-index"])
        ver = run(common + ["--verify-pack", "--wx", "--stride", "1"])
        stored[mode] = os.path.getsize(os.path.join(out, "pack-0000.vjdata"))
        led = {l.split("|")[1]: l.split("|") for l in log.splitlines() if l.startswith("LEDGER|model")}
        assert sum(int(v[5]) for v in led.values()) <= stored[mode]
        if mode == "w4":
            fmt = {k.split(".")[-1]: v[2] for k, v in led.items()}
            for leaf, want in (("wq_b", "VJ_Q4_DOT8"), ("wo_b", "VJ_Q4_DOT8"), ("wo_a", "FP8_BLOCK"),
                               ("wq_a", "verbatim"), ("wkv", "verbatim")):
                assert fmt[leaf] == want, (leaf, fmt[leaf])
            roles = {l.split("|")[1]: l.split("|") for l in ver.splitlines() if l.startswith("ROLE|model")}
            for k, v in roles.items():
                if v[2] in ("VJ_Q4_DOT8", "FP8_BLOCK"):
                    assert float(v[5]) > 0.995, (k, v)      # weight-only cosine
            w4_led = led
        else:
            base_led = led
    delta = stored["base"] - stored["w4"]
    ledger = sum(int(base_led[k][5]) - int(w4_led[k][5]) for k in base_led)
    assert delta > 0 and delta == ledger, (delta, ledger)
    print("trunk-w4 pack ok: saved %d bytes" % delta)
