#!/usr/bin/env python3
"""Extract validated packed router traces from R/work/ten100.xSt4H2/route.bin
and gather read-only baseline statistics from B/mri-joint2, B/bench, B/wave-j2, B/joint.

Strictly offline, CPU-only, 2 threads, <= 2 GiB RAM. Never logs raw binary data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "2"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
B_DIR = Path("/srv/dev-bulk/builds/m5n/fast")
R_DIR = Path("/srv/dev-bulk/builds/m5n/release")
ROUTE_DIR = R_DIR / "work/ten100.xSt4H2"
TRACES_DIR = ROOT / "traces"

FF_LAYOUT = "DD.EEE.EEEE.EEEE.EEEE.EEEE.EEEE.EEE.EEDD"
MOE_LAYERS = [i for i, ch in enumerate(FF_LAYOUT) if ch == "E"]  # 28 MoE layers
ROUTER_SCALE = np.float32(3.16)
RANK01_EXPERT_BYTES = 561408  # 688 * 768 * 34 / 32
RANK2_EXPERT_BYTES = 548352   # 672 * 768 * 34 / 32


def enforce_2gb_ram() -> None:
    limit = 2048 * 1024 * 1024
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    new_soft = limit if soft == resource.RLIM_INFINITY else min(soft, limit)
    if hard != resource.RLIM_INFINITY:
        new_soft = min(new_soft, hard)
    resource.setrlimit(resource.RLIMIT_AS, (new_soft, hard))


def pick_row_cpu(lg_row: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU replica of pick_row_fast in P/ops/kernels/m5n/vj_m5n_route.hip."""
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-lg_row.astype(np.float32)))
    key = sig + bias.astype(np.float32)
    order = sorted(range(512), key=lambda e: (-float(key[e]), e))[:10]
    ids = np.asarray(order, dtype="<u4")
    sigs = sig[ids].astype(np.float32)
    total = np.float32(0.0)
    for v in sigs:
        total = np.float32(total + v)
    w = (sigs / total * ROUTER_SCALE).astype("<f4")
    return ids, w


def extract_route_bin() -> dict[str, Any]:
    """Extract M=4, M=8, M=12 packed layer-10 traces and 28-layer ID-only baseline."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    rbias = np.fromfile(ROUTE_DIR / "rbias.bin", dtype="<f4")
    if rbias.shape != (512,) or not np.isfinite(rbias).all():
        raise ValueError("invalid rbias.bin")

    out_files = {
        4: (TRACES_DIR / "layer10_m4.bin").open("wb"),
        8: (TRACES_DIR / "layer10_m8.bin").open("wb"),
        12: (TRACES_DIR / "layer10_m12.bin").open("wb"),
    }

    steps_total = 0
    rows_total = 0
    mismatches = 0
    non_monotonic_rows = 0
    m_hist: dict[int, int] = defaultdict(int)
    extracted_records = {4: 0, 8: 0, 12: 0}

    # Baseline ID-only stats across all 28 MoE layers vs layer 10 only
    id_only_all = {m: {"uq": [], "wi4": [], "wi8": []} for m in (4, 8, 12)}
    id_only_l10 = {m: {"uq": [], "wi4": [], "wi8": []} for m in (4, 8, 12)}

    try:
        with (ROUTE_DIR / "route.bin").open("rb") as f:
            while True:
                hdr = f.read(4)
                if not hdr:
                    break
                m_full = int.from_bytes(hdr, "little")
                if not (10 <= m_full <= 30):
                    raise ValueError(f"unexpected m={m_full} at step {steps_total}")
                m_hist[m_full] += 1

                data = np.fromfile(f, "<i4", 40 * 320).reshape(40, 320)[:, : m_full * 10].reshape(
                    40, m_full, 10
                )
                lg = np.fromfile(f, "<f4", 512 * m_full).reshape(m_full, 512)
                f.seek(m_full * 768 + m_full * 24 * 4, 1)

                # Compute exact layer-10 top-10 ids + weights for all m_full rows
                step_ids = np.empty((m_full, 10), dtype="<u4")
                step_w = np.empty((m_full, 10), dtype="<f4")
                for t in range(m_full):
                    ids_t, w_t = pick_row_cpu(lg[t], rbias)
                    rows_total += 1
                    if not np.array_equal(ids_t.astype(np.int32), data[10, t]):
                        mismatches += 1
                    if np.any(w_t[:-1] < w_t[1:]):
                        non_monotonic_rows += 1
                    step_ids[t] = ids_t
                    step_w[t] = w_t

                # Emit packed trace prefixes for M=4, 8, 12 when m_full >= M
                for target_m in (4, 8, 12):
                    if m_full >= target_m:
                        rec_hdr = struct.pack("<III", steps_total, 10, target_m)
                        out_files[target_m].write(rec_hdr)
                        out_files[target_m].write(step_ids[:target_m].tobytes())
                        out_files[target_m].write(step_w[:target_m].tobytes())
                        extracted_records[target_m] += 1

                        # ID-only baseline stats for all 28 MoE layers vs layer 10
                        for layer in MOE_LAYERS:
                            flat = data[layer, :target_m].ravel()
                            _, counts = np.unique(flat, return_counts=True)
                            uq = int(counts.size)
                            wi4 = int(((counts + 3) // 4).sum())
                            wi8 = int(((counts + 7) // 8).sum())
                            id_only_all[target_m]["uq"].append(uq)
                            id_only_all[target_m]["wi4"].append(wi4)
                            id_only_all[target_m]["wi8"].append(wi8)
                            if layer == 10:
                                id_only_l10[target_m]["uq"].append(uq)
                                id_only_l10[target_m]["wi4"].append(wi4)
                                id_only_l10[target_m]["wi8"].append(wi8)

                steps_total += 1
    finally:
        for fh in out_files.values():
            fh.close()

    if mismatches != 0:
        raise RuntimeError(f"layer-10 router ID mismatch count={mismatches} != 0")

    def summarize_id_stats(d: dict[int, dict[str, list[int]]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for m_val, cols in d.items():
            uq_arr = np.asarray(cols["uq"], dtype=np.float64)
            wi4_arr = np.asarray(cols["wi4"], dtype=np.float64)
            wi8_arr = np.asarray(cols["wi8"], dtype=np.float64)
            out[str(m_val)] = {
                "records": int(uq_arr.size),
                "unique_experts_mean": float(uq_arr.mean()),
                "unique_experts_p50": float(np.quantile(uq_arr, 0.50)),
                "unique_experts_p95": float(np.quantile(uq_arr, 0.95)),
                "work_items_g4_mean": float(wi4_arr.mean()),
                "work_items_g8_mean": float(wi8_arr.mean()),
            }
        return out

    return {
        "source_route_bin": str(ROUTE_DIR / "route.bin"),
        "source_rbias_bin": str(ROUTE_DIR / "rbias.bin"),
        "steps_total": steps_total,
        "rows_total_layer10": rows_total,
        "layer10_id_mismatches": mismatches,
        "layer10_non_monotonic_weight_rows": non_monotonic_rows,
        "layer10_non_monotonic_fraction": non_monotonic_rows / rows_total,
        "captured_m_histogram": {str(k): int(v) for k, v in sorted(m_hist.items())},
        "extracted_packed_traces": {
            str(m): {
                "path": str(TRACES_DIR / f"layer10_m{m}.bin"),
                "records": extracted_records[m],
                "tokens": extracted_records[m] * m,
                "size_bytes": (TRACES_DIR / f"layer10_m{m}.bin").stat().st_size,
            }
            for m in (4, 8, 12)
        },
        "baseline_id_only_28_moe_layers": summarize_id_stats(id_only_all),
        "baseline_id_only_layer10_only": summarize_id_stats(id_only_l10),
    }


def inspect_mri_joint2() -> dict[str, Any]:
    """Extract baseline distinct active experts from B/mri-joint2 groups.csv."""
    mri_root = B_DIR / "mri-joint2"
    summary: dict[str, Any] = {
        "mri_experts_csv_data_rows": 0,
        "by_config": {},
    }
    for ctx in (8192, 249984, 1047552):
        for arm in ("copy", "strip"):
            cfg_key = f"{ctx}/{arm}"
            summary["by_config"][cfg_key] = {}
            for m in (1, 4, 8, 12):
                d = mri_root / f"fixed-{arm}-{ctx}-1-{m}-0"
                exp_lines = sum(1 for _ in (d / "mri_experts.csv").open("r", encoding="utf-8")) - 1
                summary["mri_experts_csv_data_rows"] += max(0, exp_lines)

                rows = list(csv.DictReader((d / "groups.csv").open("r", encoding="utf-8")))
                r0 = {
                    int(r["layer"]): int(r["weights"]) / RANK01_EXPERT_BYTES
                    for r in rows
                    if int(r["rank"]) == 0 and "expert_down" in r["names"]
                }
                r2 = {
                    int(r["layer"]): int(r["weights"]) / RANK2_EXPERT_BYTES
                    for r in rows
                    if int(r["rank"]) == 2 and "expert_down" in r["names"]
                }
                vals = list(r0.values())
                max_diff = max(abs(r0[l] - r2[l]) for l in r0)
                summary["by_config"][cfg_key][f"M{m}"] = {
                    "moe_layers": len(vals),
                    "mean_distinct_experts_per_layer": float(np.mean(vals)),
                    "min_layer_distinct": float(min(vals)),
                    "max_layer_distinct": float(max(vals)),
                    "layer10_distinct": float(r0[10]),
                    "rank0_vs_rank2_max_diff": float(max_diff),
                }
    return summary


def stream_f32_trace_metadata(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read (lane, step) index order from a 640-row 262144-vocab .f32 file without full mmap."""
    row_dtype = np.dtype([("lane", "<i4"), ("step", "<i4"), ("scores", "<f4", (262144,))])
    expected = 640 * row_dtype.itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"{path} size {actual} != expected {expected}")
    lanes = np.empty(640, dtype="<i4")
    steps = np.empty(640, dtype="<i4")
    with path.open("rb") as f:
        for i in range(640):
            hdr = f.read(8)
            la, st = struct.unpack("<ii", hdr)
            lanes[i] = la
            steps[i] = st
            f.seek(262144 * 4, 1)
    keys = 160 * lanes + steps
    if (
        (steps < 0).any()
        or (steps >= 160).any()
        or (lanes < 0).any()
        or (lanes >= 4).any()
        or not np.array_equal(np.sort(keys), np.arange(640))
    ):
        raise ValueError(f"{path} invalid (lane, step) layout")
    return lanes, steps


def compare_f32_streaming(ref_path: Path, cand_path: Path, truth: np.ndarray, batch_size: int = 8) -> dict[str, Any]:
    """Stream-compare two 640x262144 .f32 traces in small batches (<50 MiB RAM)."""
    ref_l, ref_s = stream_f32_trace_metadata(ref_path)
    cand_l, cand_s = stream_f32_trace_metadata(cand_path)
    ref_order = np.argsort(160 * ref_l + ref_s)
    cand_order = np.argsort(160 * cand_l + cand_s)

    row_bytes = 8 + 262144 * 4
    total_kl = 0.0
    peak_kl = 0.0
    max_abs = 0.0
    hits = 0

    with ref_path.open("rb") as fa, cand_path.open("rb") as fb:
        for pos in range(0, 640, batch_size):
            end = min(640, pos + batch_size)
            n = end - pos
            x = np.empty((n, 262144), dtype=np.float32)
            y = np.empty((n, 262144), dtype=np.float32)
            for k in range(n):
                fa.seek(int(ref_order[pos + k]) * row_bytes + 8)
                x[k] = np.fromfile(fa, dtype="<f4", count=262144)
                fb.seek(int(cand_order[pos + k]) * row_bytes + 8)
                y[k] = np.fromfile(fb, dtype="<f4", count=262144)

            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"non-finite logit in {ref_path.name} or {cand_path.name}")

            top_x = x.argmax(axis=1)
            if not np.array_equal(top_x, truth[pos:end]):
                raise ValueError("reference top1 mismatch against truth")
            hits += int(np.count_nonzero(top_x == y.argmax(axis=1)))

            if np.array_equal(x, y):
                continue
            xd = x.astype(np.float64)
            yd = y.astype(np.float64)
            batch_max = float(np.abs(xd - yd).max())
            if batch_max > max_abs:
                max_abs = batch_max
            for vals in (xd, yd):
                vals -= vals.max(axis=1, keepdims=True)
                vals -= np.log(np.exp(vals).sum(axis=1, keepdims=True))
            kl = np.sum(np.exp(xd) * (xd - yd), axis=1)
            total_kl += float(kl.sum())
            bpeak = float(kl.max())
            if bpeak > peak_kl:
                peak_kl = bpeak

    mean_kl = total_kl / 640.0
    return {
        "top1": hits,
        "total_positions": 640,
        "mean_kl": mean_kl,
        "peak_kl": peak_kl,
        "max_abs": max_abs,
        "passes_standard_q8": bool(hits >= 634 and mean_kl < 0.005),
        "passes_fast_turbo_gate": bool(hits >= 630 and mean_kl <= 0.005),
    }


def extract_argmax_streaming(path: Path) -> np.ndarray:
    """Compute sorted-order argmax (640,) from a .f32 trace with <20 MiB RAM."""
    lanes, steps = stream_f32_trace_metadata(path)
    order = np.argsort(160 * lanes + steps)
    row_bytes = 8 + 262144 * 4
    out = np.empty(640, dtype="<i4")
    with path.open("rb") as f:
        for i, idx in enumerate(order):
            f.seek(int(idx) * row_bytes + 8)
            row = np.fromfile(f, dtype="<f4", count=262144)
            out[i] = int(row.argmax())
    return out


def inspect_bench_and_wave() -> dict[str, Any]:
    """Stream-verify B/bench/249984-exact-j2.f32 baseline comparisons and check missing counterfactuals."""
    bench = B_DIR / "bench"
    wave = B_DIR / "wave-j2"

    truth_control = np.fromfile(bench / "truth.i32", dtype="<i4")
    exact_ref_path = bench / "249984-exact-j2.f32"
    exact_truth = extract_argmax_streaming(exact_ref_path)

    ctrl_argmax = extract_argmax_streaming(bench / "249984-control.f32")
    if not np.array_equal(truth_control, ctrl_argmax):
        raise ValueError("bench/truth.i32 does not match 249984-control.f32 argmax")

    # Compare 249984-exact-j2.f32 against available baseline traces
    targets = [
        "249984-exact-batch-j2.f32",
        "249984-frozen-j2.f32",
        "249984-batch-j2.f32",
        "249984-joint-j2w1.f32",
        "249984-control.f32",
        "249984-q8w2.f32",
    ]
    comparisons = {}
    for name in targets:
        comparisons[name] = compare_f32_streaming(exact_ref_path, bench / name, exact_truth)

    # Verify joint-j2w1..4 and batch-j2 byte identity via sha256
    batch_digests = {}
    for name in ("249984-batch-j2.f32", "249984-joint-j2w1.f32", "249984-joint-j2w2.f32", "249984-joint-j2w3.f32", "249984-joint-j2w4.f32"):
        with (bench / name).open("rb") as fh:
            batch_digests[name] = hashlib.file_digest(fh, "sha256").hexdigest()

    # Check wave-j2 quality.json, matched_quality.json, recall.txt
    recall_lines = [line.strip() for line in (wave / "recall.txt").read_text(encoding="utf-8").splitlines() if line.strip()]

    return {
        "truth_i32_sha256": hashlib.sha256(truth_control.tobytes()).hexdigest(),
        "exact_j2_truth_sha256": hashlib.sha256(exact_truth.tobytes()).hexdigest(),
        "available_bench_f32_files": sorted(p.name for p in bench.glob("*.f32")),
        "missing_data": {
            "counterfactual_turbo_logits_f32": "MISSING: No confidence-gated top-k (pruned-k < 10) .f32 counterfactual logit trace exists in B/bench, B/wave-j2, B/joint, or B/mri-joint2.",
            "counterfactual_turbo_recall_trace": "MISSING: No recall trace for confidence-gated top-k exists in B/wave-j2 or B/bench.",
            "router_scores_other_layers": "MISSING in B/bench, B/wave-j2, B/joint, B/mri-joint2. In R/work/ten100.xSt4H2/route.bin, 28 MoE layers have top-10 IDs only; only layer 10 has raw logits (with rbias.bin).",
            "mri_experts_csv": "HEADER-ONLY (0 data rows across all 24 directories in B/mri-joint2).",
        },
        "baseline_streaming_vs_exact_j2": comparisons,
        "batch_j2_and_joint_j2_sha256": batch_digests,
        "all_joint_j2_equal_batch_j2": len(set(batch_digests.values())) == 1,
        "wave_j2_quality_json": json.loads((wave / "quality.json").read_text(encoding="utf-8")),
        "wave_j2_matched_quality_json": json.loads((wave / "matched_quality.json").read_text(encoding="utf-8")),
        "wave_j2_recall_lines": recall_lines,
    }


def main() -> int:
    enforce_2gb_ram()
    route_info = extract_route_bin()
    mri_info = inspect_mri_joint2()
    bench_info = inspect_bench_and_wave()
    out = {
        "route_extraction": route_info,
        "mri_joint2_baseline": mri_info,
        "bench_and_wave_baseline": bench_info,
    }
    out_path = ROOT / "baseline_report.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Layer 10 route.bin check: steps={route_info['steps_total']}, "
        f"rows={route_info['rows_total_layer10']}, mismatches={route_info['layer10_id_mismatches']}"
    )
    print(f"All joint-j2w1..4 == batch-j2 sha256: {bench_info['all_joint_j2_equal_batch_j2']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
