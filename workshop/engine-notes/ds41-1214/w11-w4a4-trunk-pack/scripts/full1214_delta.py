#!/usr/bin/env python3
"""Exact full-1214 trunk byte delta: verbatim-FP8 trunk (today's w2 pack) vs --trunk-w4.

Uses the SAME byte formulas as tools/vj_fp8_pack.cpp stored_bytes():
  verbatim      : source n_bytes (FP8 = 1 B/w, BF16 = 2 B/w)
  VJ_Q4_DOT8    : r*c/2 + align4(r*c/16)           (= 0.5625 B/w)
  FP8_BLOCK     : align4(r*c) + ceil(r/br)*ceil(c/bc)*4
Geometry: w8-xray-extrapolation/model/ds41_model.py (config.json), TP=3 critical rank (rank 0).
"""
import json, math, sys

D, L, NH, HD, QL, OL, OG, MI, VOCAB, TP = 5120, 40, 64, 512, 1280, 1024, 8, 2304, 129280, 3
BLK = int(sys.argv[1]) if len(sys.argv) > 1 else 128     # FP8 scale-grid block of the wo_a re-store

a4 = lambda n: (n + 3) // 4 * 4
def q4(r, c): return r * c // 2 + a4(r * c // 16)
def fp8blk(r, c, b=BLK): return a4(r * c) + math.ceil(r / b) * math.ceil(c / b) * 4
def fp8(r, c): return r * c
def bf16(r, c): return 2 * r * c

heads_max = math.ceil(NH / TP); og_max = math.ceil(OG / TP)            # 22, 3
vocab0 = math.ceil(VOCAB / TP)                                          # 43094
sh_rows = MI // TP                                                      # 768

# role -> (full-model tensor (rows, cols), per-GPU critical-rank tensor (rows, cols))
roles = {
 "wq_a": ((QL, D),                  (QL, D)),                  # replicated
 "wkv":  ((HD, D),                  (HD, D)),                  # replicated
 "wq_b": ((NH * HD, QL),            (heads_max * HD, QL)),
 "wo_a": ((OG * OL, NH * HD // OG), (og_max * OL, NH * HD // OG)),
 "wo_b": ((D, OG * OL),             (D, og_max * OL)),
}
shared = {k: ((MI, D) if k != "w2" else (D, MI), (sh_rows, D) if k != "w2" else (D, sh_rows)) for k in ("w1", "w2", "w3")}
head = ((VOCAB, D), (vocab0, D))

def base(role, rc):  return {"wo_a": bf16}.get(role, fp8)(*rc)
def w4(role, rc):    return {"wo_a": fp8blk, "wq_a": fp8, "wkv": fp8}.get(role, q4)(*rc)

rows, out = [], {"fp8_grid_block": BLK, "layers": L, "tp": TP}
tot = {"full": [0, 0, 0], "gpu": [0, 0, 0]}  # base, w4, w4+head
for scope, idx in (("full", 0), ("gpu", 1)):
    per_layer_b = per_layer_w = 0
    detail = {}
    for r, rc in roles.items():
        b, w = base(r, rc[idx]), w4(r, rc[idx]); detail[r] = (b, w)
        per_layer_b += b; per_layer_w += w
    sb = sw = 0
    for k, rc in shared.items():
        sb += fp8(*rc[idx]); sw += q4(*rc[idx])
    detail["shared_experts(w1+w2+w3)"] = (sb, sw)
    hb, hw = fp8(*head[idx]), q4(*head[idx])
    detail["lm_head"] = (hb, hw)
    out[scope] = {
        "per_layer_attn_bytes": {"verbatim_fp8": per_layer_b, "trunk_w4": per_layer_w},
        "per_layer_shared_bytes": {"verbatim_fp8": sb, "trunk_w4": sw},
        "lm_head_bytes": {"fp8": hb, "w4": hw},
        "roles": {k: {"verbatim_fp8": v[0], "trunk_w4": v[1]} for k, v in detail.items()},
    }
    out[scope]["totals_bytes"] = {
        "verbatim_fp8": L * (per_layer_b + sb) + hb,
        "trunk_w4_head_fp8": L * (per_layer_w + sw) + hb,
        "trunk_w4_head_w4": L * (per_layer_w + sw) + hw,
    }
    t = out[scope]["totals_bytes"]
    out[scope]["delta_bytes"] = {"trunk_w4_head_fp8": t["verbatim_fp8"] - t["trunk_w4_head_fp8"],
                                 "trunk_w4_head_w4": t["verbatim_fp8"] - t["trunk_w4_head_w4"]}

MB = 1e6
g = out["gpu"]
out["sim_plug_in_MB_per_gpu_rank0"] = {
    "attn_mb_per_layer": {"FP8_verbatim(wo_a bf16)": g["per_layer_attn_bytes"]["verbatim_fp8"] / MB,
                          "MIX(q_a,kv FP8; q_b,wo_b W4; wo_a FP8)": g["per_layer_attn_bytes"]["trunk_w4"] / MB},
    "shexp_mb_per_layer": {"FP8": g["per_layer_shared_bytes"]["verbatim_fp8"] / MB,
                           "W4": g["per_layer_shared_bytes"]["trunk_w4"] / MB},
    "lmhead_mb": {"FP8": g["lm_head_bytes"]["fp8"] / MB, "W4": g["lm_head_bytes"]["w4"] / MB},
    "trunk_total_mb_per_token": {k: v / MB for k, v in g["totals_bytes"].items()},
    "saved_mb_per_token": {k: v / MB for k, v in g["delta_bytes"].items()},
}
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "/dev/stdout", "w"), indent=1)
