#!/usr/bin/env python3
"""Independent Iron Rule compiler gate & full 3D multi-rank dispatch contract verifier for neon220 (V1 & V3).

Contract enforced:
1. Invokes the real compiled `vj_m5n_engine --dump-dispatch-plan` (both V1 and `--v2` V3) driving
   `bake_template()` -> `record_block[_v2]()` -> `Queue::dispatch()` -> `set_dyn_gx/gy()` using the
   identical `attn_dyn_grid_for_pos()` helper as live replay.
2. Independently enumerates reachable positions [0, ctx_cap) for each regime and builds the exact
   per-rank, per-regime, per-router-mode, full-3D-axis (`gx x gy x gz : block [+ldsN]`) contract across
   ALL 24 histograms for BOTH V1 and V3 (48 histograms total!).
3. Runs `iron_rule_compiler_gate.py` on EVERY DISTINCT concrete 3D shape endpoint observed across ALL
   histograms (all 41 compiled kernels!).
4. Verifies 11+ adversarial negative & sensitivity controls (VGPR drift, dispatch drift, rank-2 shape
   mutation, axis swap, sparse underfill, extra rank, metadata mismatch, CLI bounds + `--dsa-topk 64`,
   closed stderr pipe SIGPIPE, `RLIMIT_FSIZE=0` SIGXFSZ, and truncated plan write rejection).
5. Reports `gate_rc`, `gate_verdict`, and `promotion_authorized` honestly without masking pre-baseline
   `verdict: null != PROVED`; `--require-proved` fails closed on any nonzero `gate_rc`.
"""
import argparse
import copy
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

ME = Path("/srv/dev-bulk/builds/m5n/neon220/work/math_engine")
HW = ME / "specs/hw/3x_mi50_gfx906.json"
GATE = ME / "tools/iron_rule_compiler_gate.py"
OUT = Path(os.environ.get("NEON220_BUILD_DIR", "/srv/dev-bulk/builds/m5n/neon220/work/build_opt"))
PROP_DIR = Path("/srv/dev-bulk/builds/m5n/neon220/work/proposals")
PLAN_V1_PATH = Path("/srv/dev-bulk/builds/m5n/neon220/work/dispatch_plan.json")
PLAN_V3_PATH = Path("/srv/dev-bulk/builds/m5n/neon220/work/dispatch_plan_v3.json")
PROP_DIR.mkdir(parents=True, exist_ok=True)

# (co_stem, max_vgpr, max_lds, dyn_lds, max_text, min_waves_per_simd)
BOUNDS = {
    # V1 kernels
    "vj_m5n_gemv_q8":                   ("vj_m5n_gemv_q8",   40, 4608,    0, 16384, 6),
    "vj_m5n_gemv_q8_hnorm":             ("vj_m5n_gemv_q8",   40, 1024, 9728, 16384, 6),
    "vj_m5n_gemv_q8_up_quant":          ("vj_m5n_gemv_q8",   40, 4800,    0, 16384, 6),
    "vj_m5n_gemv_q8_argmax":            ("vj_m5n_gemv_q8",   40, 4800,    0, 16384, 6),
    "vj_m5n_router_bf16":               ("vj_m5n_gemv_q8",   40,    0,    0, 16384, 6),
    "vj_m5n_router_f32":                ("vj_m5n_gemv_q8",   40,    0,    0, 16384, 6),
    "vj_m5n_router_topk_m1":            ("vj_m5n_moe_m1",    40, 1024,    0, 16384, 6),
    "vj_m5n_moe_up_m1":                 ("vj_m5n_moe_m1",    40, 2048,    0, 16384, 6),
    "vj_m5n_moe_down_m1":               ("vj_m5n_moe_m1",    40, 2048,    0, 16384, 6),
    "vj_m5n_moe_reduce_push768":        ("vj_m5n_moe_m1",    40, 4096,    0, 16384, 6),
    "vj_m5n_gdp_gates_f32":             ("vj_m5n_gdp_m1",    40,  512,    0, 16384, 6),
    "vj_m5n_gdp_step8":                 ("vj_m5n_gdp_m1",    40, 2560,    0, 16384, 6),
    "vj_m5n_sattn_pre_idx":             ("vj_m5n_attn_m1",   40,  512,    0, 16384, 6),
    "vj_m5n_sattn_kvq_ln":              ("vj_m5n_attn_m1",   40,  512,    0, 16384, 4),
    "vj_m5n_attn_chunk64":              ("vj_m5n_attn_m1",   40,    0, 3120, 16384, 4),
    "vj_m5n_attn_merge_quant":          ("vj_m5n_attn_m1",   40,  512,    0, 16384, 6),
    "vj_m5n_idx_prep_m1":               ("vj_m5n_idx_m1",    40,  512,    0, 16384, 6),
    "vj_m5n_idx_score_m1":              ("vj_m5n_idx_m1",    40, 1024,    0, 16384, 4),
    "vj_m5n_idx_select_m1":             ("vj_m5n_idx_m1",    40, 4096,    0, 16384, 6),
    "vj_m5n_embed_open_reads":          ("vj_m5n_bar0_glue", 40,  512,    0, 16384, 6),
    "vj_m5n_ar_push_3072":              ("vj_m5n_bar0_glue", 40,  512,    0, 16384, 6),
    "vj_m5n_ar_recv_writemix_3072":     ("vj_m5n_bar0_glue", 40,  512,    0, 16384, 6),
    "vj_m5n_ar_writemix_3072":          ("vj_m5n_bar0_glue", 40,  512,    0, 16384, 6),
    "vj_m5n_ar_recv_lat_norm_quant":    ("vj_m5n_bar0_glue", 40, 4096,    0, 16384, 6),
    "vj_m5n_argmax_final":              ("vj_m5n_bar0_glue", 40,  512,    0, 16384, 4),
    # V3 Speed-of-Light kernels (vj_m5n_v2_sol.co)
    "vj_m5n_ar_recv_wm_cells_3072":     ("vj_m5n_v2_sol",    40,  512,    0, 16384, 4),
    "vj_m5n_gemv_q8_local_v3":          ("vj_m5n_v2_sol",    40, 4800,    0, 16384, 6),
    "vj_m5n_gemv_q8_hnorm_local_v3":    ("vj_m5n_v2_sol",    40, 1024,    0, 16384, 6),
    "vj_m5n_stage_open_gdp":            ("vj_m5n_v2_sol",    40, 4096,    0, 16384, 6),
    "vj_m5n_stage_open_sattn":          ("vj_m5n_v3_sattn",  40, 4096,    0, 16384, 6),
    "vj_m5n_stage_gdp_step_topk":       ("vj_m5n_v2_sol",    40, 2560,    0, 16384, 6),
    "vj_m5n_stage_wo_moe_up":           ("vj_m5n_v2_sol",    40, 2048,    0, 16384, 6),
    "vj_m5n_stage_ar_moe_down_v3":      ("vj_m5n_v2_sol",    40, 2048,    0, 16384, 6),
    "vj_m5n_stage_moe_lat_sh_up":       ("vj_m5n_v2_sol",    40, 4096,    0, 16384, 6),
    "vj_m5n_stage_sattn_mid_v3":        ("vj_m5n_v3_sattn",  40, 4096,    0, 16384, 6),
    "vj_m5n_stage_sattn_attn_up_v3":    ("vj_m5n_v3_sattn",  40, 4800,    0, 16384, 6),
    "vj_m5n_attn_chunk64_256t":         ("vj_m5n_v3_sattn",  40, 4800,    0, 16384, 6),
    "vj_m5n_stage_sattn_merge_down_v3": ("vj_m5n_v3_sattn",  40, 2048,    0, 16384, 6),
    "vj_m5n_stage_sattn_o_lat_v3":      ("vj_m5n_v3_sattn",  40, 2048,    0, 16384, 6),
    "vj_m5n_gemv_q8_up_quant_v2":       ("vj_m5n_v2_sol",    40, 4096,    0, 16384, 6),
    "vj_m5n_gemv_q8_argmax_v2":         ("vj_m5n_v2_sol",    40, 4096,    0, 16384, 6),
}


def fmt_axis(lo, hi):
    return str(lo) if lo == hi else f"{lo}..{hi}"


def independent_regime_ranges(topk=2048, ctx_cap=32768):
    dense_chunks, sparse_chunks, sparse_scores = set(), set(), set()
    for pos in range(ctx_cap):
        n = pos + 1
        chunk_gy = (min(n, topk) + 63) // 64
        if n <= topk:
            dense_chunks.add(chunk_gy)
        else:
            sparse_chunks.add(chunk_gy)
            sparse_scores.add((n + 63) // 64)
    return {
        "dense": {"attn_chunk64": [min(dense_chunks), max(dense_chunks)]},
        "sparse": {
            "attn_chunk64": [min(sparse_chunks), max(sparse_chunks)],
            "idx_score_m1": [min(sparse_scores), max(sparse_scores)],
        },
    }


def build_independent_contract_v1(nblocks=40, topk=2048, ctx_cap=32768):
    assert nblocks == 40
    dyn = independent_regime_ranges(topk=topk, ctx_cap=ctx_cap)
    dc_lo, dc_hi = dyn["dense"]["attn_chunk64"]
    sc_lo, sc_hi = dyn["sparse"]["attn_chunk64"]
    ss_lo, ss_hi = dyn["sparse"]["idx_score_m1"]

    nh_split = [5, 5, 6]
    hs_split = [1376, 1376, 1344]
    router_modes = {}
    for rmode in ("bf16", "f32"):
        rsym = "vj_m5n_router_bf16" if rmode == "bf16" else "vj_m5n_router_f32"
        router_modes[rmode] = {}
        for rname, dense, logits in (
            ("dense_logits", True, True),
            ("dense_nologits", True, False),
            ("sparse_logits", False, True),
            ("sparse_nologits", False, False),
        ):
            router_modes[rmode][rname] = {}
            chunk_gy_str = fmt_axis(dc_lo, dc_hi) if dense else fmt_axis(sc_lo, sc_hi)
            score_gy_str = fmt_axis(ss_lo, ss_hi)
            for rk in range(3):
                nh = nh_split[rk]
                hs = hs_split[rk]
                qkvik_gx = (nh * 256 + 640 + 7) // 8
                w1_gy = (hs + 63) // 64
                sh_up_gx = hs // 32
                kvq_gx = 5 + 2 * nh
                ks = {
                    "vj_m5n_embed_open_reads":       {"dispatches": 1,  "shapes": {"1x1x1:384": 1}},
                    "vj_m5n_gemv_q8":                {"dispatches": 88, "shapes": {"360x1x1:256": 72, "64x1x1:256": 8, f"{qkvik_gx}x1x1:256": 8}},
                    "vj_m5n_gemv_q8_hnorm":          {"dispatches": 32, "shapes": {"192x1x1:256+lds9728": 32}},
                    "vj_m5n_gemv_q8_up_quant":       {"dispatches": 60, "shapes": {"128x1x1:512": 4, "24x1x1:512": 28, f"{sh_up_gx}x1x1:512": 28}},
                    rsym:                            {"dispatches": 28, "shapes": {"64x1x1:256": 28}},
                    "vj_m5n_router_topk_m1":         {"dispatches": 28, "shapes": {"1x1x1:256": 28}},
                    "vj_m5n_moe_up_m1":              {"dispatches": 28, "shapes": {f"10x{w1_gy}x1:256": 28}},
                    "vj_m5n_moe_down_m1":            {"dispatches": 28, "shapes": {"10x24x1:256": 28}},
                    "vj_m5n_moe_reduce_push768":     {"dispatches": 28, "shapes": {"1x1x1:256": 28}},
                    "vj_m5n_gdp_gates_f32":          {"dispatches": 32, "shapes": {"8x4x1:256": 32}},
                    "vj_m5n_gdp_step8":              {"dispatches": 32, "shapes": {"8x8x1:256": 32}},
                    "vj_m5n_sattn_pre_idx":          {"dispatches": 8,  "shapes": {"1x1x1:256": 8}},
                    "vj_m5n_sattn_kvq_ln":           {"dispatches": 8,  "shapes": {f"{kvq_gx}x1x1:64": 8}},
                    "vj_m5n_attn_chunk64":           {"dispatches": 8,  "shapes": {f"1x{chunk_gy_str}x1:64+lds3120": 8}},
                    "vj_m5n_attn_merge_quant":       {"dispatches": 8,  "shapes": {f"{nh}x1x1:256": 8}},
                    "vj_m5n_idx_prep_m1":            {"dispatches": 8,  "shapes": {"1x1x1:256": 8}},
                    "vj_m5n_ar_push_3072":           {"dispatches": 28, "shapes": {"1x1x1:384": 28}},
                    "vj_m5n_ar_recv_writemix_3072":  {"dispatches": 28, "shapes": {"1x1x1:384": 28}},
                    "vj_m5n_ar_writemix_3072":       {"dispatches": 44, "shapes": {"1x1x1:384": 44}},
                    "vj_m5n_ar_recv_lat_norm_quant": {"dispatches": 28, "shapes": {"1x1x1:256": 28}},
                }
                if not dense:
                    ks["vj_m5n_idx_score_m1"]  = {"dispatches": 8, "shapes": {f"1x{score_gy_str}x1:64": 8}}
                    ks["vj_m5n_idx_select_m1"] = {"dispatches": 8, "shapes": {"1x1x1:256": 8}}
                if logits:
                    ks["vj_m5n_gemv_q8_argmax"] = {"dispatches": 1, "shapes": {"360x1x1:256": 1}}
                    ks["vj_m5n_argmax_final"]   = {"dispatches": 1, "shapes": {"1x1x1:64": 1}}
                total = sum(v["dispatches"] for v in ks.values())
                router_modes[rmode][rname][f"rank_{rk}"] = {"total_packets": total, "kernels": ks}
    return {
        "source": "real_bake_template_dry_run",
        "nblocks": nblocks,
        "topk": topk,
        "ctx_cap": ctx_cap,
        "dynamic_gy": dyn,
        "router_modes": router_modes,
    }


def build_independent_contract_v3(nblocks=40, topk=2048, ctx_cap=32768):
    assert nblocks == 40
    dyn = independent_regime_ranges(topk=topk, ctx_cap=ctx_cap)
    dc_lo, dc_hi = dyn["dense"]["attn_chunk64"]
    sc_lo, sc_hi = dyn["sparse"]["attn_chunk64"]
    ss_lo, ss_hi = dyn["sparse"]["idx_score_m1"]

    nh_split = [5, 5, 6]
    hs_split = [1376, 1376, 1344]
    router_modes = {}
    for rmode in ("bf16", "f32"):
        router_modes[rmode] = {}
        for rname, dense, logits in (
            ("dense_logits", True, True),
            ("dense_nologits", True, False),
            ("sparse_logits", False, True),
            ("sparse_nologits", False, False),
        ):
            router_modes[rmode][rname] = {}
            chunk_gy_str = fmt_axis(sc_lo, sc_hi)
            score_gy_str = fmt_axis(ss_lo, ss_hi)
            for rk in range(3):
                nh = nh_split[rk]
                hs = hs_split[rk]
                qkvik_proj = (nh * 256 + 640 + 15) // 16  # 120 on ranks 0,1; 136 on rank 2
                sattn_open = qkvik_proj + 1 + 64 + 24     # 209 on ranks 0,1; 225 on rank 2
                w1_tiles = (hs + 63) // 64                # 22 on ranks 0,1; 21 on rank 2
                sh_up_gx = hs // 32                       # 43 on ranks 0,1; 42 on rank 2
                kvq_wgs = ((5 + 2 * nh) + 3) // 4         # 4 on ranks 0,1; 5 on rank 2
                mid_gx = 32 + kvq_wgs + 1                 # 37 on ranks 0,1; 38 on rank 2
                s3_base = 10 * w1_tiles + 1               # 221 on ranks 0,1; 211 on rank 2
                s3_gx_str = fmt_axis(s3_base + dc_lo, s3_base + dc_hi) if dense else str(s3_base)
                ks = {
                    "vj_m5n_embed_open_reads":          {"dispatches": 1,  "shapes": {"1x1x1:384": 1}},
                    "vj_m5n_stage_open_gdp":            {"dispatches": 32, "shapes": {"416x1x1:256": 12, "504x1x1:256": 20}},
                    "vj_m5n_stage_gdp_step_topk":       {"dispatches": 32, "shapes": {"64x1x1:256": 12, "65x1x1:256": 20}},
                    "vj_m5n_gemv_q8_hnorm_local_v3":    {"dispatches": 12, "shapes": {"96x1x1:256": 12}},
                    "vj_m5n_stage_wo_moe_up":           {"dispatches": 20, "shapes": {f"{96 + 10 * w1_tiles}x1x1:256": 20}},
                    "vj_m5n_stage_ar_moe_down_v3":      {"dispatches": 20, "shapes": {"241x1x1:256": 20}},
                    "vj_m5n_stage_moe_lat_sh_up":       {"dispatches": 20, "shapes": {f"{1 + sh_up_gx}x1x1:256": 20}},
                    "vj_m5n_stage_open_sattn":          {"dispatches": 8,  "shapes": {f"{sattn_open}x1x1:256": 8}},
                    "vj_m5n_stage_sattn_mid_v3":        {"dispatches": 8,  "shapes": {f"{mid_gx}x1x1:256": 8}},
                    "vj_m5n_stage_sattn_attn_up_v3":    {"dispatches": 8,  "shapes": {f"{s3_gx_str}x1x1:256": 8}},
                    "vj_m5n_stage_sattn_merge_down_v3": {"dispatches": 8,  "shapes": {f"{nh + 240}x1x1:256": 8}},
                    "vj_m5n_stage_sattn_o_lat_v3":      {"dispatches": 8,  "shapes": {"193x1x1:256": 8}},
                    "vj_m5n_gemv_q8_up_quant_v2":       {"dispatches": 12, "shapes": {"128x1x1:256": 4, f"{sh_up_gx}x1x1:256": 8}},
                    "vj_m5n_gemv_q8_local_v3":          {"dispatches": 32, "shapes": {"192x1x1:256": 32}},
                    "vj_m5n_ar_recv_wm_cells_3072":     {"dispatches": 52, "shapes": {"1x1x1:1024": 52}},
                }
                if not dense:
                    ks["vj_m5n_idx_score_m1"]       = {"dispatches": 8, "shapes": {f"1x{score_gy_str}x1:64": 8}}
                    ks["vj_m5n_idx_select_m1"]      = {"dispatches": 8, "shapes": {"1x1x1:256": 8}}
                    ks["vj_m5n_attn_chunk64_256t"]  = {"dispatches": 8, "shapes": {f"1x{chunk_gy_str}x1:256": 8}}
                if logits:
                    ks["vj_m5n_gemv_q8_argmax_v2"] = {"dispatches": 1, "shapes": {"360x1x1:256": 1}}
                    ks["vj_m5n_argmax_final"]      = {"dispatches": 1, "shapes": {"1x1x1:64": 1}}
                total = sum(v["dispatches"] for v in ks.values())
                router_modes[rmode][rname][f"rank_{rk}"] = {"total_packets": total, "kernels": ks}
    return {
        "source": "real_bake_template_dry_run",
        "nblocks": nblocks,
        "topk": topk,
        "ctx_cap": ctx_cap,
        "dynamic_gy": dyn,
        "router_modes": router_modes,
    }


def verify_plan_against_contract(plan, contract):
    errors = []
    if set(plan.keys()) != set(contract.keys()):
        errors.append(f"top-level keys mismatch: {sorted(plan.keys())} != {sorted(contract.keys())}")
        return errors
    for field in ("source", "nblocks", "topk", "ctx_cap", "dynamic_gy"):
        if plan.get(field) != contract.get(field):
            errors.append(f"metadata mismatch for {field}: got={plan.get(field)} expected={contract.get(field)}")
    rm_got = plan.get("router_modes", {})
    rm_exp = contract["router_modes"]
    if set(rm_got.keys()) != set(rm_exp.keys()):
        errors.append(f"router_modes keys mismatch: {sorted(rm_got.keys())} != {sorted(rm_exp.keys())}")
        return errors
    for rmode, exp_regimes in rm_exp.items():
        got_regimes = rm_got[rmode]
        if set(got_regimes.keys()) != set(exp_regimes.keys()):
            errors.append(f"{rmode} regime keys mismatch: {sorted(got_regimes.keys())} != {sorted(exp_regimes.keys())}")
            continue
        for rname, exp_ranks in exp_regimes.items():
            got_ranks = got_regimes[rname]
            if set(got_ranks.keys()) != set(exp_ranks.keys()):
                errors.append(f"{rmode}.{rname} rank keys mismatch: {sorted(got_ranks.keys())} != {sorted(exp_ranks.keys())}")
                continue
            for rk_name, exp_rk in exp_ranks.items():
                got_rk = got_ranks[rk_name]
                if got_rk != exp_rk:
                    errors.append(f"MISMATCH {rmode}.{rname}.{rk_name}: got={got_rk} expected={exp_rk}")
    return errors


def parse_3d_shape(sh):
    """Parse `gx x gy x gz : block [+ldsN]` where gx and/or gy may be `lo..hi`."""
    base, dlds = (sh.split("+lds")[0], int(sh.split("+lds")[1])) if "+lds" in sh else (sh, 0)
    grid_str, blk_str = base.split(":")
    gx_s, gy_s, gz_s = grid_str.split("x")
    gxs = [int(x) for x in gx_s.split("..")] if ".." in gx_s else [int(gx_s)]
    gys = [int(x) for x in gy_s.split("..")] if ".." in gy_s else [int(gy_s)]
    gz, bs = int(gz_s), int(blk_str)
    return gxs, gys, gz, bs, dlds


def expand_concrete_shapes(plan, tag_prefix):
    seen = set()
    items = []
    for rmode in ("bf16", "f32"):
        for rname in ("dense_logits", "dense_nologits", "sparse_logits", "sparse_nologits"):
            for rk in ("rank_0", "rank_1", "rank_2"):
                ks = plan["router_modes"][rmode][rname][rk]["kernels"]
                for sym, info in ks.items():
                    for sh, cnt in info["shapes"].items():
                        gxs, gys, gz, bs, dlds = parse_3d_shape(sh)
                        for gx in gxs:
                            for gy in gys:
                                key = (sym, gx, gy, gz, bs, dlds, cnt)
                                if key not in seen:
                                    seen.add(key)
                                    items.append((sym, cnt, gx, gy, gz, bs, dlds, f"{tag_prefix}/{rmode}/{rname}/{rk}"))
    return sorted(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-proved", action="store_true")
    ap.add_argument("--verdict", default=None)
    args = ap.parse_args()

    # 1) Refresh BOTH V1 and V3 real dry-run dispatch plans from compiled vj_m5n_engine
    subprocess.run([str(OUT / "vj_m5n_engine"), "--dump-dispatch-plan", str(PLAN_V1_PATH)], check=True)
    subprocess.run([str(OUT / "vj_m5n_engine"), "--v2", "--dump-dispatch-plan", str(PLAN_V3_PATH)], check=True)
    plan_v1 = json.loads(PLAN_V1_PATH.read_text())
    plan_v3 = json.loads(PLAN_V3_PATH.read_text())

    # 2) CLI bounds rejection, --dsa-topk sensitivity (BOTH V1 & V3), SIGPIPE, SIGXFSZ, and truncation checks
    for bad_args in (["--layers", "0"], ["--dsa-topk", "0"], ["--dsa-topk", "2049"]):
        rb = subprocess.run([str(OUT / "vj_m5n_engine"), "--dump-dispatch-plan", "/dev/null", *bad_args],
                            capture_output=True, text=True)
        if rb.returncode != 1:
            print(f"FAIL: invalid CLI {bad_args} returned {rb.returncode} (expected 1)")
            sys.exit(1)

    r_fd, w_fd = os.pipe()
    os.close(r_fd)
    try:
        rp = subprocess.run([str(OUT / "vj_m5n_engine"), "--dump-dispatch-plan", "/dev/stdout", "--layers", "0"],
                            stderr=w_fd, stdout=subprocess.PIPE, restore_signals=True)
    finally:
        os.close(w_fd)
    if rp.returncode != 1:
        print(f"FAIL: closed stderr pipe returned {rp.returncode} (expected 1, NOT -13 SIGPIPE!)")
        sys.exit(1)

    mfd = os.memfd_create("neon220_fsize_ctrl")
    try:
        rf = subprocess.run([str(OUT / "vj_m5n_engine"), "--dump-dispatch-plan", "/dev/stdout", "--layers", "0"],
                            stderr=mfd, stdout=subprocess.PIPE, restore_signals=True,
                            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0)))
    finally:
        os.close(mfd)
    if rf.returncode != 1:
        print(f"FAIL: RLIMIT_FSIZE=0 regular stderr returned {rf.returncode} (expected 1, NOT -25 SIGXFSZ!)")
        sys.exit(1)

    mfd_out = os.memfd_create("neon220_plan_trunc")
    try:
        rt = subprocess.run([str(OUT / "vj_m5n_engine"), "--dump-dispatch-plan", "/dev/stdout"],
                            stdout=mfd_out, stderr=subprocess.PIPE, restore_signals=True,
                            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096)))
    finally:
        os.close(mfd_out)
    if rt.returncode != 1:
        print(f"FAIL: truncated --dump-dispatch-plan under RLIMIT_FSIZE=4096 returned {rt.returncode} (expected 1)")
        sys.exit(1)

    for vflag, cfn in (([], build_independent_contract_v1), (["--v2"], build_independent_contract_v3)):
        r_tk = subprocess.run([str(OUT / "vj_m5n_engine"), *vflag, "--dump-dispatch-plan", "/dev/stdout", "--dsa-topk", "64"],
                              capture_output=True, text=True, check=True)
        errs_tk = verify_plan_against_contract(json.loads(r_tk.stdout), cfn(nblocks=40, topk=64, ctx_cap=32768))
        if errs_tk:
            print(f"FAIL: --dsa-topk 64 contract mismatch ({vflag}): {errs_tk[:3]}")
            sys.exit(1)

    # 3) Verify ALL 48 histograms (24 V1 + 24 V3) against independent 3D contracts
    c_v1 = build_independent_contract_v1(nblocks=40, topk=2048, ctx_cap=32768)
    c_v3 = build_independent_contract_v3(nblocks=40, topk=2048, ctx_cap=32768)
    for lbl, pl, ct in (("V1", plan_v1, c_v1), ("V3", plan_v3, c_v3)):
        errs = verify_plan_against_contract(pl, ct)
        if errs:
            print(f"FAIL: {lbl} dispatch plan differs from independent 3D contract:")
            for e in errs[:5]:
                print(" ", e)
            sys.exit(1)

    # 4) Run iron_rule_compiler_gate.py on EVERY DISTINCT concrete 3D shape endpoint across ALL 48 histograms!
    combined = {}
    for item in expand_concrete_shapes(plan_v1, "v1") + expand_concrete_shapes(plan_v3, "v3"):
        key = item[:7]
        if key not in combined:
            combined[key] = item
    concrete = sorted(combined.values())
    summary_rows = []
    all_rc_zero = True
    gated_symbols = set()

    for sym, disp, gx, gy, gz, bs, dlds, origin in concrete:
        if sym not in BOUNDS:
            print(f"FAIL: engine dispatches uncataloged kernel {sym}")
            sys.exit(1)
        co, mv, ml, exp_dlds, mt, mw = BOUNDS[sym]
        if dlds != exp_dlds:
            print(f"FAIL {sym}: dynamic_lds mismatch {dlds} != {exp_dlds}")
            sys.exit(1)
        gated_symbols.add(sym)
        grd = gx * gy * gz
        tag_id = f"neon220_{sym}_g{gx}x{gy}x{gz}_b{bs}"
        prop = {
            "id": tag_id,
            "kernel_symbol": sym,
            "code_constraints": {
                "max_vgpr_count": mv,
                "max_lds_bytes": ml,
                "dynamic_lds_bytes": dlds,
                "max_text_bytes": mt,
                "max_scratch_bytes": 0,
                "max_vgpr_spill_count": 0,
                "max_sgpr_spill_count": 0,
                "max_flat_load": 0,
                "max_s_bfe_i64": 0,
                "min_waves_per_simd": mw,
                "block_size": bs,
                "dispatches": disp,
                "grid": grd,
            },
        }
        if args.verdict:
            prop["verdict"] = args.verdict
        pfile = PROP_DIR / f"{tag_id}.json"
        pfile.write_text(json.dumps(prop, indent=2))
        r = subprocess.run([
            "python3", str(GATE), "--hw", str(HW), "--proposal", str(pfile),
            "--hsaco", str(OUT / f"{co}.co"),
            "--actual-dispatches", str(disp), "--actual-grid", str(grd), "--actual-block", str(bs),
        ], capture_output=True, text=True)
        d = json.loads(r.stdout)
        if r.returncode != 0:
            all_rc_zero = False
        drifts = d.get("drift_items", [])
        non_verdict = [x for x in drifts if x.get("metric") != "verdict"]
        if non_verdict or "actual" not in d:
            print(f"FAIL {tag_id}: resource/ISA/dispatch drift = {non_verdict}")
            sys.exit(1)
        if args.require_proved and (r.returncode != 0 or not d.get("promotion_authorized")):
            print(f"FAIL {tag_id}: --require-proved set but rc={r.returncode}, drifts={drifts}")
            sys.exit(1)
        k = d["actual"]
        x4s = f"{k['x4_per_wait']:.2f}" if k["x4_per_wait"] is not None else "n/a"
        st_tag = "FULL_PASS" if (r.returncode == 0 and d.get("promotion_authorized")) else "RESOURCE_OK(PRE_BASE)"
        print(f"{st_tag:<22} {sym:<33} g={gx}x{gy}x{gz:<2}({grd:>3}) b={bs:>4} d={disp:>2} vgpr={k['vgpr_count']:>2} "
              f"w/S={k['waves_per_simd']:>4.1f} lds={k['lds_bytes']:>4}+{dlds:<4} text={k['text_bytes']:>5} flat={k['flat_load']} x4/w={x4s}")
        summary_rows.append({
            "symbol": sym,
            "co": f"{co}.co",
            "origin": origin,
            "dispatches": disp,
            "grid_3d": [gx, gy, gz],
            "grid": grd,
            "block": bs,
            "dynamic_lds": dlds,
            "gate_rc": r.returncode,
            "gate_verdict": d.get("verdict"),
            "promotion_authorized": d.get("promotion_authorized", False),
            "drift_metrics": [x.get("metric") for x in drifts],
            "vgpr": k["vgpr_count"],
            "sgpr": k["sgpr_count"],
            "waves_per_simd": k["waves_per_simd"],
            "lds": k["lds_bytes"],
            "text": k["text_bytes"],
            "flat_load": k["flat_load"],
            "mul32": k["v_mul_lo_u32"],
            "x4_per_wait": k["x4_per_wait"],
            "hsaco_sha256": d["hsaco_sha256"],
            "descriptor_sha256": k["descriptor_sha256"],
        })

    if gated_symbols != set(BOUNDS.keys()):
        print(f"FAIL: missing symbols from gate: {set(BOUNDS.keys()) - gated_symbols}")
        sys.exit(1)

    # 5) Adversarial negative controls (V1 + V3)
    neg_v = PROP_DIR / "neon220_neg_ctrl_vgpr.json"
    neg_v.write_text(json.dumps({
        "id": "neon220_neg_ctrl_vgpr", "kernel_symbol": "vj_m5n_gemv_q8_local_v3",
        "code_constraints": {"max_vgpr_count": 24, "block_size": 256, "dispatches": 32, "grid": 192},
    }, indent=2))
    rn1 = subprocess.run([
        "python3", str(GATE), "--hw", str(HW), "--proposal", str(neg_v),
        "--hsaco", str(OUT / "vj_m5n_v2_sol.co"), "--actual-dispatches", "32", "--actual-grid", "192", "--actual-block", "256",
    ], capture_output=True, text=True)
    if rn1.returncode != 2 or not any(x.get("metric") == "vgpr_count" for x in json.loads(rn1.stdout).get("drift_items", [])):
        print("NEGATIVE CONTROL (VGPR) FAILED")
        sys.exit(1)

    neg_d = PROP_DIR / "neon220_neg_ctrl_disp.json"
    neg_d.write_text(json.dumps({
        "id": "neon220_neg_ctrl_disp", "kernel_symbol": "vj_m5n_stage_ar_moe_down_v3",
        "code_constraints": {"max_vgpr_count": 40, "block_size": 256, "dispatches": 28, "grid": 241},
    }, indent=2))
    rn2 = subprocess.run([
        "python3", str(GATE), "--hw", str(HW), "--proposal", str(neg_d),
        "--hsaco", str(OUT / "vj_m5n_v2_sol.co"), "--actual-dispatches", "20", "--actual-grid", "241", "--actual-block", "256",
    ], capture_output=True, text=True)
    if rn2.returncode != 2 or not any(x.get("metric") == "dispatches" for x in json.loads(rn2.stdout).get("drift_items", [])):
        print("NEGATIVE CONTROL (DISPATCH) FAILED")
        sys.exit(1)

    # Contract negative controls on BOTH V1 and V3
    p_w1 = copy.deepcopy(plan_v1)
    p_w1["router_modes"]["bf16"]["sparse_logits"]["rank_2"]["kernels"]["vj_m5n_moe_up_m1"]["shapes"] = {"10x20x1:256": 28}
    if not verify_plan_against_contract(p_w1, c_v1):
        print("NEGATIVE CONTROL (V1 RANK-2 W1) FAILED"); sys.exit(1)

    p_v3_gx = copy.deepcopy(plan_v3)
    p_v3_gx["router_modes"]["bf16"]["dense_logits"]["rank_2"]["kernels"]["vj_m5n_stage_sattn_attn_up_v3"]["shapes"] = {"212..242x1x1:256": 8}
    if not verify_plan_against_contract(p_v3_gx, c_v3):
        print("NEGATIVE CONTROL (V3 DYNAMIC GX) FAILED"); sys.exit(1)

    p_swap = copy.deepcopy(plan_v1)
    p_swap["router_modes"]["bf16"]["sparse_logits"]["rank_2"]["kernels"]["vj_m5n_moe_up_m1"]["shapes"] = {"21x10x1:256": 28}
    if not verify_plan_against_contract(p_swap, c_v1):
        print("NEGATIVE CONTROL (AXIS SWAP) FAILED"); sys.exit(1)

    p_su = copy.deepcopy(plan_v3)
    p_su["router_modes"]["bf16"]["sparse_logits"]["rank_0"]["kernels"]["vj_m5n_attn_chunk64_256t"]["shapes"] = {"1x1..32x1:256": 8}
    if not verify_plan_against_contract(p_su, c_v3):
        print("NEGATIVE CONTROL (V3 SPARSE UNDERFILL) FAILED"); sys.exit(1)

    p_rk = copy.deepcopy(plan_v3)
    p_rk["router_modes"]["bf16"]["dense_logits"]["rank_3"] = copy.deepcopy(p_rk["router_modes"]["bf16"]["dense_logits"]["rank_0"])
    if not verify_plan_against_contract(p_rk, c_v3):
        print("NEGATIVE CONTROL (EXTRA RANK) FAILED"); sys.exit(1)

    p_meta = copy.deepcopy(plan_v3)
    p_meta["topk"] = 64
    if not verify_plan_against_contract(p_meta, c_v3):
        print("NEGATIVE CONTROL (METADATA) FAILED"); sys.exit(1)

    report = {
        "mode": "FULL_IRON_RULE_GATE" if args.require_proved else "RESOURCE_AND_MULTI_RANK_CONTRACT_PRE_BASELINE",
        "all_gate_rc_zero": all_rc_zero,
        "all_promotion_authorized": all(x["promotion_authorized"] for x in summary_rows),
        "unique_symbols": len(gated_symbols),
        "concrete_shape_cases": len(summary_rows),
        "histograms_verified": 48,
        "dispatch_plans": {"v1": str(PLAN_V1_PATH), "v3": str(PLAN_V3_PATH)},
        "negative_controls_passed": 12,
        "cases": summary_rows,
    }
    Path("/srv/dev-bulk/builds/m5n/neon220/work/compiler_gate_summary.json").write_text(json.dumps(report, indent=2))
    print("PASS ALL 12 NEGATIVE/SENSITIVITY CONTROLS (VGPR, dispatches, V1/V3 rank-2 & dynamic-gx, axis-swap, "
          "sparse-underfill, extra-rank, metadata, CLI bounds/topk=64, SIGPIPE, SIGXFSZ, plan truncation)")
    print(f"SUMMARY: {len(gated_symbols)} unique symbols, {len(summary_rows)} distinct 3D multi-rank shapes across 48 histograms; "
          f"resource/ISA/contract drift=0; promotion_authorized={report['all_promotion_authorized']}")


if __name__ == "__main__":
    main()
