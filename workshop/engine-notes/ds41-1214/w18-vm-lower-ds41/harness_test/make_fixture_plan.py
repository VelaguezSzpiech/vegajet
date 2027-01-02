#!/usr/bin/env python3
"""Synthetic ds41-plan/1 fixture (full 40L) from config + MEMORY numbers. NOT engine output: it exists so the
harness is testable before the C++ lowering lands. Rank-0 total is pinned to 3.1038 GB (--trunk-w4, head FP8)."""
import json, sys
TP = 3
RATIOS = [0,0]+[2]*18+[1]*20           # config compress_ratios[:40]
ENGRAM = {1, 14}
INDEX_SRC = {2, 8, 14, 20, 24, 28, 32, 36}
GB = 1e9
ROUTED, TRUNK, ROUTER = 1.0035*GB, 2.0348*GB, 0.0655*GB   # rank0 bytes (MEMORY.md, w16/w11)
HEAD = 0.22*GB
def build():
    layers = []
    trunk_l = (TRUNK - HEAD) / 40
    for L, r in enumerate(RATIOS):
        cls = "swa" if r == 0 else ("csa" if r == 2 else "hca")
        idx = L in INDEX_SRC
        a = {"attn": 0.62*trunk_l, "indexer": (0.05*trunk_l if idx else 0), "compressor": (0.03*trunk_l if r else 0),
             "router": ROUTER/40, "routed_experts": ROUTED/40, "shared_expert": 0.30*trunk_l,
             "hc": 0.0*trunk_l + 4096*24*0, "engram_rows": (6*8*256 if L in ENGRAM else 0), "norms": 0.0}
        a["norms"] = trunk_l - a["attn"] - a["indexer"] - a["compressor"] - a["shared_expert"]
        a = {k: int(v*TP) for k, v in a.items()}          # whole-model bytes (rank0 * tp)
        a["total"] = sum(a.values())
        layers.append({"layer": L, "class": cls, "compress_ratio": r, "has_indexer": idx, "has_engram": L in ENGRAM,
            "launches": 2 + (1 if idx else 0) + (1 if L in ENGRAM else 0), "ops": {"GemvQ8Dp4a": 14, "GemvQ2Dot8": 2, "GemvQ3Dot8": 1, "ArTile": 2},
            "generic_fallbacks": 0, "bad_descriptors": 0, "lowered": True, "active_bytes": a,
            "active_bytes_per_rank": a["total"]//TP, "fmt": {"routed": "VJ_Q2/Q3_DOT8", "trunk": "VJ_Q4_DOT8"}})
    head = {"ops": {"ArResRmsQ8": 1, "GemvQ8Dp4a": 1, "ReduceArgmax": 1}, "active_bytes": int(HEAD*TP), "launches": 1}
    tot = sum(l["active_bytes"]["total"] for l in layers) + head["active_bytes"]
    return {"schema": "ds41-plan/1", "model": "FIXTURE-synthetic-ds41-40L", "source": "safetensors", "recipe": "b-trunk-w4",
            "tp": TP, "n_layers": 40, "layers": layers, "head": head,
            "dspark": {"layers": 3, "launches": 6, "active_bytes": int(0.290*GB*TP), "m": 6},
            "totals": {"launches": sum(l["launches"] for l in layers)+1, "active_bytes": tot, "active_bytes_rank0": tot//TP,
                       "generic_fallbacks": 0, "bad_descriptors": 0, "missing": []},
            "guards": {"validate_config": "ok", "straight_coverage": "fixture"}}
if __name__ == "__main__":
    json.dump(build(), open(sys.argv[1] if len(sys.argv) > 1 else "fixture_plan_40L.json", "w"), indent=1)
