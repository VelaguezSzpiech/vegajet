#!/usr/bin/env python3
"""Per-layer expert keep list for the ds41-mini13 hard-gate pack.

Backbone source counts: 24 experts on 9 layers, 192 on layer 2.
Recipe B's 5/12 keeps 10 of 24 (r1k6). Layer 2 explicitly keeps 160 of 192 so the
packed checkpoint still selects the r3k6 router variant (129-192 kept experts).
DSpark mtp.0/1/2 are not pruned by vj_fp8_pack (no layers.<N> id in their names),
so their 128 experts remain and select r2k3.
"""
import json
keep = {"n_expert": 192, "layers": []}
for L in range(10):
    n = 192 if L == 2 else 24
    want = 160 if L == 2 else 10
    keep["layers"].append({"layer": L, "keep": list(range(want))})
with open("/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/keep160.json", "w") as f:
    json.dump(keep, f)
print("layers:", [(e["layer"], len(e["keep"])) for e in keep["layers"]])
