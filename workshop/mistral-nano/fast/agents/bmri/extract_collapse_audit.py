#!/usr/bin/env python3
"""Reproducible audit of Wave1 fast M1/4/8/12 rank0 trace boundaries and attribution
around `collapse` and `expert_up` from B/jointWave1.log and P/tools/m5n/vj_m5n_engine.cpp.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

K_MIXERS = "GGGAGGGAGGGGAGGGGAGGGGAGGGGAGGGGAGGGAGGG"
K_FFNS = "DD.EEE.EEEE.EEEE.EEEE.EEEE.EEEE.EEE.EEDD"
TP_RANKS = 3
EXPERT_HS_R0 = 1376
EXPERT_LAT_DIM = 768
# b.stride on rank 0: align256(1376*768/2 + align4(1376*768/32)) = align256(528384 + 33024) = 561408
EXPERT_STRIDE_R0 = ((EXPERT_HS_R0 * EXPERT_LAT_DIM // 2 + ((EXPERT_HS_R0 * EXPERT_LAT_DIM // 32 + 3) & ~3)) + 255) // 256 * 256


def layer_kind(layer: int) -> str:
    if layer == -2:
        return "embed"
    if layer == 40:
        return "vocab"
    return f"{K_MIXERS[layer]}+{K_FFNS[layer]}"


def select_v_splits(m: int, cols: int, rows: int, nseg: int, gate_wgs: int, router_wgs: int, has_xd: bool) -> tuple[int, int, int, str]:
    """Mirror vj_m5n_engine.cpp launch() / record_argmax() split selection on rank 0."""
    if rows >= 87000 and nseg == 1 and not gate_wgs and not router_wgs:
        if m <= 4:
            v, h, splits = 6, 2 + 6 // 4, 4
        elif m <= 7:
            v, h, splits = 10, 2 + 10 // 4, 4
        else:
            code = 5 if (m == 8 or m >= 25 or (13 <= m <= 16)) else (17 if (m <= 10 or (17 <= m <= 20)) else 29)
            v, h, splits = 44 + code, 4 + code // 12, 4
        return v, h, splits, f"a{v-44}" if v >= 44 else f"b{v}"

    fixed = m >= 8 and cols == 3072 and not has_xd
    if fixed:
        if gate_wgs and router_wgs:
            code = 17 if m in (10, 18, 20) else (29 if m in (12, 24) else 5)
        elif router_wgs:
            code = 21 if m in (17, 19, 20) else (11 if (m % 4 == 0 or m == 30) else 34)
        elif gate_wgs:
            code = 11 if m <= 16 else (23 if m <= 21 else (34 if m <= 24 else (21 if m <= 27 else 11)))
        elif rows == 4096:
            code = 23 if (m <= 10 or m == 20) else (11 if (m <= 14 or m >= 28) else (23 if m <= 16 else 34))
        else:
            code = 11 if m == 16 else (23 if (m <= 21 or m >= 27) else 34)
        v = 44 + code
        h = 4 + code // 12
        splits = 8 if (code % 12 >= 6) else 4
        return v, h, splits, f"a{code}"

    if cols == 3072:
        if gate_wgs:
            v = 11 if not router_wgs else (3 if m <= 8 else (7 if m <= 10 else 10))
        elif router_wgs:
            v = 2 if m <= 8 else (7 if m <= 10 else (10 if m <= 16 else 11))
        elif rows == 4096:
            v = 9 if m >= 25 else 11
        else:
            v = 7 if m <= 10 else 11
        if m < 8:
            v = (v & ~3) | (2 if (gate_wgs and router_wgs) else 3)
    elif cols == 1536:
        v = 34 if m <= 16 else 38
    elif cols == 4096:
        v = 42 if (12 <= m <= 16) else 34
    elif cols == 512:
        v = 30 if m <= 8 else (42 if m <= 13 else (34 if m <= 16 else (38 if m <= 20 else 42)))
    else:
        v = 30 if m <= 4 else (34 if m <= 10 else (38 if m <= 23 else 42))
    h = 2 + (v % 24) // 4
    splits = 1 << (v & 3)
    return v, h, splits, f"b{v}"


def parse_joint_wave1(log_path: Path, widths=(1, 4, 8, 12)):
    """Extract FAST_VARIANT fixed fast -> FAST_ARM tags fixed 8192 (and paired verify spans)."""
    variant = None
    arm = None
    tags_by_m = {m: [] for m in widths}
    shapes_by_m = {m: [] for m in widths}
    verify_by_m = {}

    for line in log_path.read_text().splitlines():
        if line.startswith("FAST_VARIANT "):
            variant = line.split()[1:3]
        elif line.startswith("FAST_ARM "):
            t = line.split()
            arm = (t[1], t[2], int(t[3]), int(t[4]), int(t[5]), int(t[6]), int(t[7]))
        elif variant == ["fixed", "fast"] and arm and arm[2] == 8192 and arm[4] in widths:
            m = arm[4]
            if arm[0] == "verify" and arm[1] == "fixed":
                if line.startswith("CARD_SPAN "):
                    verify_by_m.setdefault(m, {})["card_span_ms"] = float(line.split()[1])
                elif line.startswith("VERIFY "):
                    verify_by_m.setdefault(m, {})["wall_ms"] = float(line.split()[4])
            elif arm[0] == "tags" and arm[1] == "fixed":
                if line.startswith("shape "):
                    shapes_by_m[m].append(tuple(map(int, line.split()[1:])))
                elif line.startswith("TAG_MRI "):
                    p = line.split()
                    if p[2] == "0":
                        layer_str, kname_idx = p[3].split("/", 1)
                        kname, idx_str = kname_idx.split("#", 1)
                        tags_by_m[m].append(
                            dict(
                                m=int(p[1]),
                                rank=int(p[2]),
                                layer=int(layer_str),
                                kernel=kname,
                                idx=int(idx_str),
                                ms=float(p[4]),
                                weights=int(p[5]),
                                count=float(p[6]),
                                names=p[7],
                            )
                        )
    for m in widths:
        tags_by_m[m].sort(key=lambda r: r["idx"])
    return tags_by_m, shapes_by_m, verify_by_m


def parse_mri_md(mri_md_path: Path) -> dict[str, dict[int, float]]:
    """Parse ## 8192 fast table from B/wave-1/MRI.md."""
    out = {}
    in_8192 = False
    for line in mri_md_path.read_text().splitlines():
        if line.startswith("## 8192 fast"):
            in_8192 = True
            continue
        if in_8192 and line.startswith("## "):
            break
        if in_8192 and line.startswith("|") and not line.startswith("| Kernel") and not line.startswith("| ---"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            out[cols[0]] = {1: float(cols[1]), 4: float(cols[2]), 8: float(cols[3]), 12: float(cols[4])}
    return out


def verify_shape_lines(shapes: list[tuple[int, ...]], m: int) -> dict[str, int]:
    """Verify the 300 rank-0 shape lines from FastSet::launch match layer architecture."""
    assert len(shapes) == 300, f"Expected 300 shape lines for M={m}, got {len(shapes)}"
    by_seg_signature = collections.Counter()
    for sh in shapes:
        # shape m rg nseg g.rows g.cols g.flags router_wgs gate_wgs
        sm, rg, nseg, rows, cols, flags, rw, gw = sh
        assert sm == m
        by_seg_signature[(nseg, rows, cols, flags, rw > 0, gw > 0)] += 1
    return {str(k): v for k, v in sorted(by_seg_signature.items())}


def classify_collapse_and_projections(tags: list[dict], m: int) -> list[dict]:
    """Classify every TAG_MRI entry around FastSet/collapse/expert_up/ep on rank 0."""
    by_layer = collections.defaultdict(list)
    for row in tags:
        by_layer[row["layer"]].append(row)

    classified = []
    for layer in sorted(by_layer):
        kind = layer_kind(layer)
        rows = by_layer[layer]
        for pos, r in enumerate(rows):
            k = r["kernel"]
            if k not in ("collapse", "ep", "solo_down", "once_strip4", "vj_m5n_stage2_lanes_large", "vj_m5n_up_lat_fast_m4") and not (
                k == "tile2d" and r["names"] != "-"
            ):
                continue

            prev_k = rows[pos - 1]["kernel"] if pos > 0 else None
            prev_names = rows[pos - 1]["names"] if pos > 0 else None
            prev2_k = rows[pos - 2]["kernel"] if pos > 1 else None

            if k == "ep":
                op = "ep_up_dense" if kind == "G+D" else "ep_up_moe"
                shape = (4096, 3072) if kind == "G+D" else (1376, 3072)
                classified.append(
                    dict(r, kind=kind, op=op, rows=shape[0], cols=shape[1], nseg=1, has_xd=False, v=-1, mod="ep", h=0, splits=0, bundled=None)
                )
                continue

            if layer == 40:
                op, shape, has_xd, gate_wgs, router_wgs, nseg = "vocab", (87392, 3072), False, 0, 0, 1
            elif kind in ("G+D", "G+."):
                if k == "solo8" or (k == "tile2d" and "+qkvo+" in r["names"]) or (k == "collapse" and prev_names == "+qkvo+"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "open_qkvo", (6144, 3072), False, 8, 0, 4
                elif (k == "solo_down" and r["names"] == "-") or (k == "tile2d" and prev_k == "norm64") or (k == "collapse" and prev2_k == "norm64"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "o_gdp", (3072, 512), True, 0, 0, 1
                elif "+up+" in r["names"] or (k == "collapse" and prev_names == "+up+"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "ffn_up_dense", (4096, 3072), False, 0, 0, 1
                elif "+down+" in r["names"] or (k == "collapse" and prev_names == "+down+"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "ffn_down_dense", (3072, 4096), True, 0, 0, 1
                else:
                    raise ValueError(f"Unclassified {kind} row: {r}")
            elif kind == "G+E":
                if "+qkvo+" in r["names"] or (k == "collapse" and "+qkvo+" in (prev_names or "")):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "open_qkvo_lat", (6912, 3072), False, 8, 128, 5
                elif (k == "solo_down" and r["names"] == "+expert_up+") or (k == "tile2d" and prev_k == "norm64") or (k == "collapse" and prev2_k == "norm64"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "o_gdp", (3072, 512), True, 0, 0, 1
                elif k == "vj_m5n_up_lat_fast_m4" or (k == "collapse" and prev_k == "vj_m5n_up_lat_fast_m4"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "ffn_up_moe", (1376, 3072), False, 0, 0, 1
                elif "+down_lat+" in r["names"] or (k == "collapse" and prev_names == "+down_lat+"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "ffn_down_moe", (3072, 1632), True, 0, 0, 1
                else:
                    raise ValueError(f"Unclassified {kind} row: {r}")
            elif kind == "A+E":
                if "+qkvik+" in r["names"] or (k == "collapse" and "+qkvik+" in (prev_names or "")):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "open_qkvik_lat", (2944, 3072), False, 0, 128, 5
                elif "+idx_q+" in r["names"] or (k == "collapse" and prev_names == "+idx_q+"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "idx_q", (512, 3072), False, 0, 0, 1
                elif k == "vj_m5n_stage2_lanes_large":
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "stage2_expert_up", (1376, 768), False, 0, 0, 1
                elif "+o+" in r["names"] or (k == "collapse" and prev_names == "+o+"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "o_attn", (3072, 1536), True, 0, 0, 1
                elif k == "vj_m5n_up_lat_fast_m4" or (k == "collapse" and prev_k == "vj_m5n_up_lat_fast_m4"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "ffn_up_moe", (1376, 3072), False, 0, 0, 1
                elif "+down_lat+" in r["names"] or (k == "collapse" and prev_names == "+down_lat+"):
                    op, shape, has_xd, gate_wgs, router_wgs, nseg = "ffn_down_moe", (3072, 1632), True, 0, 0, 1
                else:
                    raise ValueError(f"Unclassified {kind} row: {r}")
            else:
                raise ValueError(f"Unknown layer kind {kind}")

            v, h, splits, mod = select_v_splits(m, shape[1], shape[0], nseg, gate_wgs, router_wgs, has_xd)
            bundled = None
            if k == "collapse" and op == "o_gdp" and kind == "G+E":
                bundled = "collapse+expert_up"
            elif k == "collapse" and op == "open_qkvik_lat":
                bundled = "collapse+fmv_idx_proj"
            elif k == "solo_down" and op == "o_gdp" and kind == "G+E":
                bundled = "solo_down+expert_up"
            elif k == "vj_m5n_stage2_lanes_large":
                bundled = "idx_prep+expert_up"
            elif k == "vj_m5n_up_lat_fast_m4":
                bundled = "up_lat_fast_m4+tile2d_or_solo8_up"

            classified.append(
                dict(
                    r,
                    kind=kind,
                    op=op,
                    rows=shape[0],
                    cols=shape[1],
                    nseg=nseg,
                    has_xd=has_xd,
                    v=v,
                    mod=mod,
                    h=h,
                    splits=splits,
                    bundled=bundled,
                )
            )
    return classified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("/srv/dev-bulk/builds/m5n/fast/jointWave1.log"))
    parser.add_argument("--mri-md", type=Path, default=Path("/srv/dev-bulk/builds/m5n/fast/wave-1/MRI.md"))
    parser.add_argument("--out-dir", type=Path, default=Path("/srv/dev-bulk/builds/m5n/fast/agents/bmri"))
    args = parser.parse_args()

    widths = (1, 4, 8, 12)
    tags_by_m, shapes_by_m, verify_by_m = parse_joint_wave1(args.log, widths)
    mri_md = parse_mri_md(args.mri_md)

    summary = {"widths": {}, "mri_md_8192_fast": mri_md, "expert_stride_r0": EXPERT_STRIDE_R0}
    lines = []
    lines.append("Wave1 Fast (8192, fixed fast) Rank-0 Trace Boundary & Collapse/Expert_Up Audit")
    lines.append("=" * 80)

    for m in widths:
        tags = tags_by_m[m]
        shape_sig = verify_shape_lines(shapes_by_m[m], m)
        classified = classify_collapse_and_projections(tags, m)
        total_rank0_ms = sum(r["ms"] for r in tags)
        card_span_ms = verify_by_m[m]["card_span_ms"]
        wall_ms = verify_by_m[m]["wall_ms"]

        collapses = [c for c in classified if c["kernel"] == "collapse"]
        pure_coll = [c for c in collapses if c["bundled"] is None]
        bundled_xup_coll = [c for c in collapses if c["bundled"] == "collapse+expert_up"]
        bundled_fmv_coll = [c for c in collapses if c["bundled"] == "collapse+fmv_idx_proj"]

        # Non-MoE GDP o_gdp collapse mean (12 layers: G+D and G+.)
        non_moe_o_coll = [c for c in pure_coll if c["op"] == "o_gdp"]
        mean_o_coll_ms = sum(c["ms"] for c in non_moe_o_coll) / len(non_moe_o_coll) if non_moe_o_coll else 0.0

        # Non-bundled splits=8 collapse mean for open_qkvo (12 layers) as reference for open_qkvik_lat pure collapse
        open_qkvo_coll = [c for c in pure_coll if c["op"] == "open_qkvo"]
        mean_open_qkvo_coll_ms = sum(c["ms"] for c in open_qkvo_coll) / len(open_qkvo_coll) if open_qkvo_coll else 0.0

        # M=1 solo_down baseline
        non_moe_o_solo = [c for c in classified if c["kernel"] == "solo_down" and c["op"] == "o_gdp" and c["bundled"] is None]
        bundled_o_solo = [c for c in classified if c["kernel"] == "solo_down" and c["bundled"] == "solo_down+expert_up"]
        mean_o_solo_ms = sum(c["ms"] for c in non_moe_o_solo) / len(non_moe_o_solo) if non_moe_o_solo else 0.0

        ae_xup = [c for c in classified if c["kernel"] == "vj_m5n_stage2_lanes_large"]
        ep_rows = [c for c in classified if c["kernel"] == "ep"]

        ge_distinct = [c["weights"] / EXPERT_STRIDE_R0 for c in (bundled_o_solo if m == 1 else bundled_xup_coll)]
        ae_distinct = [c["weights"] / EXPERT_STRIDE_R0 for c in ae_xup]

        if m == 1:
            raw_collapse_total = sum(c["ms"] for c in collapses)
            est_ge_o_collapse = 0.0
            est_ge_expert_up = sum(c["ms"] for c in bundled_o_solo) - len(bundled_o_solo) * mean_o_solo_ms
            est_ae_open_collapse = 0.0
            est_ae_fmv_overhead = 0.0
            actual_collapse_est = raw_collapse_total
            actual_collapse_excl_fmv = raw_collapse_total
        else:
            raw_collapse_total = sum(c["ms"] for c in collapses)
            est_ge_o_collapse = len(bundled_xup_coll) * mean_o_coll_ms
            est_ge_expert_up = sum(c["ms"] for c in bundled_xup_coll) - est_ge_o_collapse
            # open_qkvik_lat (2944x3072, nseg=5, splits=8) has fmv(idx_proj) bundled; bound pure collapse by open_qkvo mean
            est_ae_open_collapse = len(bundled_fmv_coll) * mean_open_qkvo_coll_ms
            est_ae_fmv_overhead = sum(c["ms"] for c in bundled_fmv_coll) - est_ae_open_collapse
            actual_collapse_est = sum(c["ms"] for c in pure_coll) + sum(c["ms"] for c in bundled_fmv_coll) + est_ge_o_collapse
            actual_collapse_excl_fmv = sum(c["ms"] for c in pure_coll) + est_ae_open_collapse + est_ge_o_collapse

        # Breakdown by split, shape, and operation (using measured raw for pure/fmv and G+D/G+. mean for G+E o_gdp)
        by_split = collections.defaultdict(lambda: [0, 0.0, 0.0])  # [calls, incl_fmv_ms, excl_fmv_ms]
        by_op = collections.defaultdict(lambda: [0, 0.0, 0.0, 0, "", 0, 0])  # [calls, incl_fmv_ms, excl_fmv_ms, splits, shape_str, read_B, write_B]
        by_shape = collections.defaultdict(lambda: [0, 0.0, 0.0, 0])

        for c in collapses:
            ms_val = mean_o_coll_ms if c["bundled"] == "collapse+expert_up" else c["ms"]
            ms_excl_fmv = (
                mean_o_coll_ms
                if c["bundled"] == "collapse+expert_up"
                else (mean_open_qkvo_coll_ms if c["bundled"] == "collapse+fmv_idx_proj" else c["ms"])
            )
            read_bytes = c["splits"] * c["rows"] * m * 4
            write_bytes = c["rows"] * m * 4
            by_split[c["splits"]][0] += 1
            by_split[c["splits"]][1] += ms_val
            by_split[c["splits"]][2] += ms_excl_fmv
            shape_str = f"{c['rows']}x{c['cols']}"
            by_op[c["op"]][0] += 1
            by_op[c["op"]][1] += ms_val
            by_op[c["op"]][2] += ms_excl_fmv
            by_op[c["op"]][3] = c["splits"]
            by_op[c["op"]][4] = shape_str
            by_op[c["op"]][5] += read_bytes
            by_op[c["op"]][6] += write_bytes
            by_shape[(shape_str, c["splits"])][0] += 1
            by_shape[(shape_str, c["splits"])][1] += ms_val
            by_shape[(shape_str, c["splits"])][2] += ms_excl_fmv
            by_shape[(shape_str, c["splits"])][3] = c["splits"]

        ep_ms = sum(c["ms"] for c in ep_rows)
        ep_bound = sum(v[1] for op, v in by_op.items() if op in ("ffn_up_dense", "ffn_up_moe"))
        mix_bound_all = sum(v[1] for op, v in by_op.items() if op in ("o_gdp", "o_attn", "ffn_down_dense", "ffn_down_moe"))
        mix_bound_critical = mix_bound_all - est_ge_o_collapse
        vocab_bound = by_op.get("vocab", [0, 0.0])[1]
        open_bound_raw = sum(v[1] for op, v in by_op.items() if op in ("open_qkvo", "open_qkvo_lat", "open_qkvik_lat", "idx_q"))
        open_bound_excl_fmv = sum(v[2] for op, v in by_op.items() if op in ("open_qkvo", "open_qkvo_lat", "open_qkvik_lat", "idx_q"))
        open_bound_critical = open_bound_excl_fmv - est_ae_open_collapse

        mri_collapse_ms = mri_md["collapse"][m]
        mri_ep_ms = mri_md["ep"][m]
        scale_ratio = mri_collapse_ms / raw_collapse_total if raw_collapse_total > 0 else 1.0

        wrec = dict(
            m=m,
            verify_wall_ms=wall_ms,
            verify_card_span_ms=card_span_ms,
            rank0_tag_sum_ms=total_rank0_ms,
            rank0_tag_groups=len(tags),
            shape_signatures=shape_sig,
            mri_md_collapse_ms=mri_collapse_ms,
            mri_md_ep_ms=mri_ep_ms,
            mri_scale_ratio=scale_ratio,
            raw_rank0_collapse_ms=raw_collapse_total,
            raw_rank0_collapse_calls=len(collapses),
            pure_collapse_ms=sum(c["ms"] for c in pure_coll),
            pure_collapse_calls=len(pure_coll),
            bundled_collapse_plus_xup_ms=sum(c["ms"] for c in bundled_xup_coll),
            bundled_collapse_plus_xup_calls=len(bundled_xup_coll),
            bundled_collapse_plus_xup_bytes=sum(c["weights"] for c in bundled_xup_coll),
            bundled_collapse_plus_fmv_ms=sum(c["ms"] for c in bundled_fmv_coll),
            bundled_collapse_plus_fmv_calls=len(bundled_fmv_coll),
            bundled_solo_down_plus_xup_ms=sum(c["ms"] for c in bundled_o_solo),
            bundled_solo_down_plus_xup_bytes=sum(c["weights"] for c in bundled_o_solo),
            mean_pure_o_gdp_collapse_ms=mean_o_coll_ms,
            mean_pure_o_gdp_solo_down_ms=mean_o_solo_ms,
            mean_open_qkvo_collapse_ms=mean_open_qkvo_coll_ms,
            est_ge_o_collapse_ms=est_ge_o_collapse,
            est_ge_expert_up_ms=est_ge_expert_up,
            est_ae_open_collapse_ms=est_ae_open_collapse,
            est_ae_fmv_overhead_ms=est_ae_fmv_overhead,
            actual_collapse_incl_fmv_ms=actual_collapse_est,
            actual_collapse_excl_fmv_ms=actual_collapse_excl_fmv,
            actual_collapse_excl_fmv_mri_scaled_ms=actual_collapse_excl_fmv * scale_ratio,
            ep_rank0_ms=ep_ms,
            ep_calls=len(ep_rows),
            ae_stage2_expert_up_ms=sum(c["ms"] for c in ae_xup),
            ae_stage2_expert_up_bytes=sum(c["weights"] for c in ae_xup),
            ge_distinct_experts_min_max_mean=[
                round(min(ge_distinct), 2),
                round(max(ge_distinct), 2),
                round(sum(ge_distinct) / len(ge_distinct), 2),
            ],
            ae_distinct_experts_min_max_mean=[
                round(min(ae_distinct), 2),
                round(max(ae_distinct), 2),
                round(sum(ae_distinct) / len(ae_distinct), 2),
            ],
            by_split={str(k): {"calls": v[0], "est_ms": v[1], "excl_fmv_ms": v[2]} for k, v in sorted(by_split.items())},
            by_op={
                k: {
                    "calls": v[0],
                    "incl_fmv_ms": v[1],
                    "excl_fmv_ms": v[2],
                    "splits": v[3],
                    "shape": v[4],
                    "partial_read_bytes": v[5],
                    "output_write_bytes": v[6],
                }
                for k, v in sorted(by_op.items())
            },
            by_shape={f"{k[0]}_s{k[1]}": {"calls": v[0], "incl_fmv_ms": v[1], "excl_fmv_ms": v[2], "splits": v[3]} for k, v in sorted(by_shape.items())},
            opportunity_bounds_rank0_ms=dict(
                all_collapse_excl_fmv=actual_collapse_excl_fmv,
                all_collapse_incl_fmv=actual_collapse_est,
                critical_non_overlapped_collapse=actual_collapse_excl_fmv - est_ge_o_collapse - est_ae_open_collapse,
                overlapped_ge_o_behind_expert_up=est_ge_o_collapse,
                overlapped_ae_open_beside_fmv=est_ae_open_collapse,
                fuse_ep_into_collapse_upper=ep_bound,
                ep_eliminated_launches_upper=ep_ms,
                move_to_mix_o_and_down_all=mix_bound_all,
                move_to_mix_o_and_down_critical=mix_bound_critical,
                move_to_argmax_vocab=vocab_bound,
                fuse_open_and_idxq_excl_fmv=open_bound_excl_fmv,
                fuse_open_and_idxq_critical=open_bound_critical,
            ),
            once_strip4_ms=sum(c["ms"] for c in classified if c["kernel"] == "once_strip4"),
            once_strip4_calls=sum(1 for c in classified if c["kernel"] == "once_strip4"),
            up_lat_plus_up_ms=sum(c["ms"] for c in classified if c["kernel"] == "vj_m5n_up_lat_fast_m4"),
            up_lat_plus_up_bytes=sum(c["weights"] for c in classified if c["kernel"] == "vj_m5n_up_lat_fast_m4"),
        )
        summary["widths"][str(m)] = wrec

        lines.append(f"\n--- M={m} (verify wall={wall_ms:.4f} ms, card_span={card_span_ms:.4f} ms, rank0 tag_sum={total_rank0_ms:.4f} ms, groups={len(tags)}) ---")
        lines.append(
            f"  MRI.md collapse={mri_collapse_ms:.4f} ms (ep={mri_ep_ms:.4f} ms) | "
            f"Raw rank0 collapse={raw_collapse_total:.4f} ms ({len(collapses)} calls)"
        )
        if m == 1:
            lines.append(
                f"  M=1 solo_down +expert_up+ (20 G+E): {wrec['bundled_solo_down_plus_xup_ms']:.4f} ms, {wrec['bundled_solo_down_plus_xup_bytes']:,} B "
                f"(non-MoE solo_down mean={mean_o_solo_ms*1000:.2f} us/call -> est expert_up={est_ge_expert_up:.4f} ms)"
            )
            lines.append(f"  M=1 pure collapse (layer 40 vocab only): {actual_collapse_est:.4f} ms (1 call)")
        else:
            lines.append(
                f"  Pure collapse (-, excl A+E open): {wrec['pure_collapse_ms']:.4f} ms ({wrec['pure_collapse_calls']} calls) | "
                f"Bundled G+E collapse (+expert_up+, 20): {wrec['bundled_collapse_plus_xup_ms']:.4f} ms, {wrec['bundled_collapse_plus_xup_bytes']:,} B | "
                f"Bundled A+E open collapse (+fmv_idx_proj, 8): {wrec['bundled_collapse_plus_fmv_ms']:.4f} ms"
            )
            lines.append(
                f"  Separated G+E o_gdp collapse (20 * {mean_o_coll_ms*1000:.2f} us): {est_ge_o_collapse:.4f} ms | "
                f"Est bundled expert_up: {est_ge_expert_up:.4f} ms ({est_ge_expert_up*1000/20:.2f} us/layer)"
            )
            lines.append(
                f"  Separated A+E open collapse (est 8 * {mean_open_qkvo_coll_ms*1000:.2f} us): {est_ae_open_collapse:.4f} ms | "
                f"Est bundled fmv(idx_proj) overhead: {est_ae_fmv_overhead:.4f} ms ({est_ae_fmv_overhead*1000/8:.2f} us/layer)"
            )
            lines.append(
                f"  Actual collapse total (rank0 est): {actual_collapse_excl_fmv:.4f} ms excl fmv "
                f"({actual_collapse_est:.4f} ms incl fmv) | ~{actual_collapse_excl_fmv*scale_ratio:.4f} ms at MRI.md scale ({scale_ratio:.3f}x)"
            )
        lines.append(
            f"  A+E stage2_lanes_large (+expert_up+, 8 layers): {wrec['ae_stage2_expert_up_ms']:.4f} ms "
            f"({wrec['ae_stage2_expert_up_ms']*1000/8:.2f} us/layer), {wrec['ae_stage2_expert_up_bytes']:,} B | "
            f"ep (32 layers): {ep_ms:.4f} ms"
        )
        lines.append(
            f"  Distinct experts/layer: G+E min/max/mean={wrec['ge_distinct_experts_min_max_mean'][0]}/{wrec['ge_distinct_experts_min_max_mean'][1]}/{wrec['ge_distinct_experts_min_max_mean'][2]:.2f} | "
            f"A+E={wrec['ae_distinct_experts_min_max_mean'][0]}/{wrec['ae_distinct_experts_min_max_mean'][1]}/{wrec['ae_distinct_experts_min_max_mean'][2]:.2f}"
        )
        lines.append("  By split (actual collapse est):")
        for sp, sv in sorted(by_split.items()):
            lines.append(f"    SPLIT_K={sp}: calls={sv[0]:3d}, excl_fmv_ms={sv[2]:.4f}, incl_fmv_ms={sv[1]:.4f}")
        lines.append("  By operation & shape (actual collapse est):")
        for op, ov in sorted(by_op.items()):
            lines.append(
                f"    {op:16s} shape={ov[4]:11s} split={ov[3]} calls={ov[0]:2d} "
                f"excl_fmv_ms={ov[2]:.4f} (incl={ov[1]:.4f}, {ov[2]*1000/ov[0]:.2f} us/call) "
                f"part_rd={ov[5]/1e6:.2f}MB out_wr={ov[6]/1e6:.2f}MB"
            )
        lines.append(
            f"  Opportunity bounds (rank0 est ms): total_excl_fmv={actual_collapse_excl_fmv:.4f} "
            f"(non-overlapped critical={actual_collapse_excl_fmv - est_ge_o_collapse - est_ae_open_collapse:.4f}) | "
            f"fuse_ep(collapse_up={ep_bound:.4f}, ep={ep_ms:.4f}) | "
            f"move_to_mix(critical={mix_bound_critical:.4f}, all={mix_bound_all:.4f}) | "
            f"move_to_argmax(vocab)={vocab_bound:.4f} | "
            f"fuse_open/idx_q(critical={open_bound_critical:.4f}, excl_fmv={open_bound_excl_fmv:.4f})"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "collapse_audit_data.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / "collapse_audit_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
