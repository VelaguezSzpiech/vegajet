import json, subprocess, sys
M = "/srv/dev-bulk/builds/m5n/mtp-prefill/work/math_engine"
BUILD = "/srv/dev-bulk/builds/m5n/moe-attn/work/gate"
BLOCK = {"quant": 64, "router_topk": 64, "router_plan": 256, "moe_up": 256, "moe_down": 256, "moe_reduce": 64,
         "moe_norm": 256, "layernorm": 256, "kv_append": 64, "attn_q": 64, "idx_prep": 256, "idx_score": 64,
         "idx_select": 256, "attn_chunk": 256, "attn_merge": 256}
MOE = ["quant", "router_topk", "router_plan", "moe_up", "moe_down", "moe_reduce", "moe_norm"]
for name, block in [(n, b) for n, b in BLOCK.items() if n not in MOE]:
    obj = f"{BUILD}/vj_m5n_{'moe' if name in MOE else 'attn'}.hsaco"
    p = {"kernels": [{"name": f"vj_m5n_{name}", "max_vgpr": 64, "max_text_bytes": 16384, "block_size": block,
                      "max_scratch_bytes": 0, "max_vgpr_spill_count": 0, "max_sgpr_spill_count": 0}]}
    path = f"/srv/dev-bulk/builds/m5n/moe-attn/work/gate/{name}.json"
    json.dump(p, open(path, "w"))
    r = subprocess.run([sys.executable, "-B", f"{M}/tools/iron_rule_compiler_gate.py", "--hw",
                        f"{M}/specs/hw/3x_mi50_gfx906.json", "--proposal", path, "--hsaco", obj],
                       capture_output=True, text=True)
    o = json.loads(r.stdout)
    a = o.get("actual", {})
    drift = [(d.get("metric"), d.get("actual", d.get("error"))) for d in o.get("drift_items", [])]
    print(f"{name:12s} {o['verdict']:15s} vgpr {a.get('vgpr_count')} waves/SIMD {a.get('waves_per_simd')} "
          f"text {a.get('text_bytes')} drift {drift}")
