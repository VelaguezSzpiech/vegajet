#!/usr/bin/env python3
"""Offline CPU CLI for confidence-gated top-k routing study.

Consumes a packed little-endian binary trace with repeating records:
  uint32 step, uint32 layer, uint32 M, M*10 uint32 ids, M*10 float32 weights

Validates structure and values strictly, computes baseline (k=10) and
confidence-gated top-k unique active experts and grouped work-items under
renormalized tail-mass thresholds, and outputs structured JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Apply thread limits before importing numpy so BLAS/OpenMP pools stay bounded.
def _configure_env_threads(threads: int) -> None:
    val = str(threads)
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = val


_configure_env_threads(2)

import numpy as np  # noqa: E402

TOP_K = 10
HEADER_FMT = "<III"
HEADER_BYTES = struct.calcsize(HEADER_FMT)  # 12 bytes


class TraceValidationError(ValueError):
    """Raised when a packed trace fails structural or value validation."""


def apply_resource_limits(threads: int, max_ram_mb: int) -> None:
    """Enforce thread env vars and virtual address space limit <= max_ram_mb."""
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if max_ram_mb < 64:
        raise ValueError(f"max_ram_mb must be >= 64, got {max_ram_mb}")
    _configure_env_threads(threads)
    limit_bytes = max_ram_mb * 1024 * 1024
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    new_soft = limit_bytes if soft == resource.RLIM_INFINITY else min(soft, limit_bytes)
    if hard != resource.RLIM_INFINITY:
        new_soft = min(new_soft, hard)
    resource.setrlimit(resource.RLIMIT_AS, (new_soft, hard))


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.quantile(arr, 0.50)),
        "p95": float(np.quantile(arr, 0.95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _work_items_from_ids(flat_ids: np.ndarray, group_size: int) -> tuple[int, int]:
    """Return (unique_active_experts, grouped_work_items) for 1D expert IDs."""
    if flat_ids.size == 0:
        return 0, 0
    _, counts = np.unique(flat_ids, return_counts=True)
    active = int(counts.size)
    items = int(((counts + group_size - 1) // group_size).sum())
    return active, items


def iter_packed_records(
    path: Path,
    *,
    n_experts: int = 512,
    max_m: int = 4096,
    allow_duplicate_keys: bool = False,
):
    """Stream and validate records from a packed router trace file."""
    if not path.exists():
        raise TraceValidationError(f"trace file does not exist: {path}")
    if not path.is_file():
        raise TraceValidationError(f"trace path is not a regular file: {path}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise TraceValidationError(f"trace file is empty (0 bytes): {path}")
    if size_bytes < HEADER_BYTES:
        raise TraceValidationError(
            f"trace file smaller than 12-byte header ({size_bytes} bytes): {path}"
        )

    seen_keys: set[tuple[int, int]] = set()
    offset = 0
    record_idx = 0

    with path.open("rb") as f:
        while offset < size_bytes:
            rem = size_bytes - offset
            if rem < HEADER_BYTES:
                raise TraceValidationError(
                    f"truncated header at byte offset {offset}: {rem} bytes remaining (< {HEADER_BYTES})"
                )
            hdr = f.read(HEADER_BYTES)
            if len(hdr) != HEADER_BYTES:
                raise TraceValidationError(f"short read on header at offset {offset}")
            step, layer, m = struct.unpack(HEADER_FMT, hdr)
            offset += HEADER_BYTES

            if m == 0 or m > max_m:
                raise TraceValidationError(
                    f"invalid M={m} at record {record_idx} (step={step}, layer={layer}); expected 1..{max_m}"
                )

            ids_bytes = m * TOP_K * 4
            w_bytes = m * TOP_K * 4
            payload_bytes = ids_bytes + w_bytes
            if size_bytes - offset < payload_bytes:
                raise TraceValidationError(
                    f"truncated payload at record {record_idx} (step={step}, layer={layer}, M={m}): "
                    f"need {payload_bytes} bytes, only {size_bytes - offset} remaining"
                )

            if not allow_duplicate_keys:
                key = (step, layer)
                if key in seen_keys:
                    raise TraceValidationError(
                        f"duplicate (step={step}, layer={layer}) at record {record_idx}"
                    )
                seen_keys.add(key)

            raw_ids = f.read(ids_bytes)
            raw_w = f.read(w_bytes)
            if len(raw_ids) != ids_bytes or len(raw_w) != w_bytes:
                raise TraceValidationError(f"short read on payload at record {record_idx}")
            offset += payload_bytes

            ids = np.frombuffer(raw_ids, dtype="<u4").reshape(m, TOP_K)
            weights = np.frombuffer(raw_w, dtype="<f4").reshape(m, TOP_K)

            if np.any(ids >= n_experts):
                bad = int(ids[ids >= n_experts][0])
                raise TraceValidationError(
                    f"out-of-range expert id {bad} (>= {n_experts}) at record {record_idx} "
                    f"(step={step}, layer={layer})"
                )

            # Check distinct top-10 IDs per token row.
            sorted_ids = np.sort(ids, axis=1)
            if np.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]):
                raise TraceValidationError(
                    f"duplicate expert id within token row at record {record_idx} "
                    f"(step={step}, layer={layer})"
                )

            if not np.all(np.isfinite(weights)):
                raise TraceValidationError(
                    f"non-finite weight (NaN/Inf) at record {record_idx} (step={step}, layer={layer})"
                )
            if np.any(weights < 0.0):
                bad_w = float(weights[weights < 0.0][0])
                raise TraceValidationError(
                    f"negative weight {bad_w} at record {record_idx} (step={step}, layer={layer})"
                )

            row_sums = weights.astype(np.float64).sum(axis=1)
            if np.any(row_sums <= 0.0):
                raise TraceValidationError(
                    f"non-positive row weight sum at record {record_idx} (step={step}, layer={layer})"
                )

            yield step, layer, m, ids, weights
            record_idx += 1


def _init_bucket() -> dict[str, Any]:
    return {
        "records": 0,
        "tokens": 0,
        "kept_edges": 0,
        "baseline_edges": 0,
        "unique_experts": [],
        "baseline_unique_experts": [],
        "work_items": [],
        "baseline_work_items": [],
        "dropped_mass": [],
        "k_hist": defaultdict(int),
        "renorm_max_rel_err": 0.0,
    }


def _finalize_bucket(b: dict[str, Any], is_baseline: bool = False) -> dict[str, Any]:
    tokens = b["tokens"]
    records = b["records"]
    uq_stats = _quantiles(b["unique_experts"])
    wi_stats = _quantiles(b["work_items"])
    uq_total = int(sum(b["unique_experts"]))
    wi_total = int(sum(b["work_items"]))

    out: dict[str, Any] = {
        "records": records,
        "tokens": tokens,
        "kept_edges": b["kept_edges"],
        "mean_k": (b["kept_edges"] / tokens) if tokens else 0.0,
        "unique_experts_total": uq_total,
        "unique_experts_mean_per_record": uq_stats["mean"],
        "unique_experts_p50": uq_stats["p50"],
        "unique_experts_p95": uq_stats["p95"],
        "unique_experts_min": uq_stats["min"],
        "unique_experts_max": uq_stats["max"],
        "work_items_total": wi_total,
        "work_items_mean_per_record": wi_stats["mean"],
        "work_items_p50": wi_stats["p50"],
        "work_items_p95": wi_stats["p95"],
        "work_items_min": wi_stats["min"],
        "work_items_max": wi_stats["max"],
    }
    if is_baseline:
        out["edges"] = b["kept_edges"]
        out["work_items_per_edge"] = (wi_total / b["kept_edges"]) if b["kept_edges"] else 0.0
    else:
        base_uq = sum(b["baseline_unique_experts"])
        base_wi = sum(b["baseline_work_items"])
        base_edges = b["baseline_edges"]
        dm = _quantiles(b["dropped_mass"])
        out["edges_ratio"] = (b["kept_edges"] / base_edges) if base_edges else 0.0
        out["unique_experts_ratio"] = (uq_total / base_uq) if base_uq else 0.0
        out["unique_experts_saved_mean"] = ((base_uq - uq_total) / records) if records else 0.0
        out["work_items_ratio"] = (wi_total / base_wi) if base_wi else 0.0
        out["work_items_saved_mean"] = ((base_wi - wi_total) / records) if records else 0.0
        out["k_histogram"] = {str(k): int(v) for k, v in sorted(b["k_hist"].items())}
        out["dropped_mass_mean"] = dm["mean"]
        out["dropped_mass_p95"] = dm["p95"]
        out["dropped_mass_max"] = dm["max"]
        out["renorm_sum_max_rel_err"] = b["renorm_max_rel_err"]
    return out


def analyze_trace(
    path: Path,
    *,
    min_ks: list[int],
    thresholds: list[float],
    group_size: int = 4,
    n_experts: int = 512,
    max_m: int = 4096,
    order: str = "weight",
    allow_duplicate_keys: bool = False,
) -> dict[str, Any]:
    """Run baseline + confidence-gated top-k study on a packed trace."""
    if not min_ks:
        raise ValueError("min_ks must be non-empty")
    for mk in min_ks:
        if mk < 1 or mk > TOP_K:
            raise ValueError(f"min_k must be in 1..{TOP_K}, got {mk}")
    if not thresholds:
        raise ValueError("thresholds must be non-empty")
    for tau in thresholds:
        if not math.isfinite(tau) or tau < 0.0 or tau > 1.0:
            raise ValueError(f"threshold must be finite in [0.0, 1.0], got {tau}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if order not in ("weight", "rank"):
        raise ValueError(f"order must be 'weight' or 'rank', got {order!r}")

    combos = [(mk, tau) for mk in min_ks for tau in thresholds]
    base_overall = _init_bucket()
    base_by_m: dict[int, dict[str, Any]] = defaultdict(_init_bucket)
    sweep_overall = {c: _init_bucket() for c in combos}
    sweep_by_m: dict[tuple[int, float], dict[int, dict[str, Any]]] = {
        c: defaultdict(_init_bucket) for c in combos
    }

    distinct_steps: set[int] = set()
    distinct_layers: set[int] = set()
    m_values: set[int] = set()
    n_records = 0
    total_tokens = 0

    for step, layer, m, ids, weights in iter_packed_records(
        path,
        n_experts=n_experts,
        max_m=max_m,
        allow_duplicate_keys=allow_duplicate_keys,
    ):
        n_records += 1
        total_tokens += m
        distinct_steps.add(step)
        distinct_layers.add(layer)
        m_values.add(m)

        w64 = weights.astype(np.float64)
        row_sums = w64.sum(axis=1, keepdims=True)
        probs = w64 / row_sums

        if order == "weight":
            # Sort descending by probability (stable tie-break by trace rank).
            perm = np.argsort(-probs, axis=1, kind="stable")
            ord_ids = np.take_along_axis(ids, perm, axis=1)
            ord_probs = np.take_along_axis(probs, perm, axis=1)
            ord_w = np.take_along_axis(w64, perm, axis=1)
        else:
            ord_ids = ids
            ord_probs = probs
            ord_w = w64

        base_uq, base_wi = _work_items_from_ids(ids.ravel(), group_size)
        for bucket in (base_overall, base_by_m[m]):
            bucket["records"] += 1
            bucket["tokens"] += m
            bucket["kept_edges"] += m * TOP_K
            bucket["unique_experts"].append(base_uq)
            bucket["work_items"].append(base_wi)

        # Prefix cumulative kept mass for k = 1..10 -> shape (m, 10)
        cum_mass = np.cumsum(ord_probs, axis=1)
        # Tail mass dropped if keeping k experts (1-indexed k = 1..10)
        tail_mass = np.maximum(0.0, 1.0 - cum_mass)

        for mk, tau in combos:
            c = (mk, tau)
            # Candidate k in mk..10: find first k >= mk with tail_mass[:, k-1] <= tau.
            # tail_mass[:, 9] is ~0.0 (clamp to 0.0) so k=10 always satisfies tau >= 0.
            tail_slice = tail_mass[:, mk - 1 :].copy()
            tail_slice[:, -1] = 0.0
            feasible = tail_slice <= (tau + 1e-12)
            rel_idx = np.argmax(feasible, axis=1)
            ks = mk + rel_idx  # shape (m,)

            kept_ids_list = []
            max_rel_err = 0.0
            dropped = np.empty(m, dtype=np.float64)
            for row_i in range(m):
                k_i = int(ks[row_i])
                kept_ids_list.append(ord_ids[row_i, :k_i])
                dropped[row_i] = float(tail_mass[row_i, k_i - 1])
                kept_w = ord_w[row_i, :k_i]
                kept_sum = float(kept_w.sum())
                orig_sum = float(row_sums[row_i, 0])
                renorm_w = kept_w * (orig_sum / kept_sum)
                rel_err = abs(float(renorm_w.sum()) - orig_sum) / orig_sum
                if rel_err > max_rel_err:
                    max_rel_err = rel_err

            kept_flat = np.concatenate(kept_ids_list)
            uq, wi = _work_items_from_ids(kept_flat, group_size)
            kept_edges = int(kept_flat.size)

            for bucket in (sweep_overall[c], sweep_by_m[c][m]):
                bucket["records"] += 1
                bucket["tokens"] += m
                bucket["kept_edges"] += kept_edges
                bucket["baseline_edges"] += m * TOP_K
                bucket["unique_experts"].append(uq)
                bucket["baseline_unique_experts"].append(base_uq)
                bucket["work_items"].append(wi)
                bucket["baseline_work_items"].append(base_wi)
                bucket["dropped_mass"].extend(dropped.tolist())
                bucket["renorm_max_rel_err"] = max(bucket["renorm_max_rel_err"], max_rel_err)
                for k_val in ks.tolist():
                    bucket["k_hist"][int(k_val)] += 1

    return {
        "schema_version": "1.0",
        "input": {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "records": n_records,
            "total_tokens": total_tokens,
            "distinct_steps": len(distinct_steps),
            "distinct_layers": sorted(distinct_layers),
            "m_values": sorted(m_values),
            "n_experts": n_experts,
            "top_k_input": TOP_K,
            "group_size": group_size,
            "pruning_order": order,
        },
        "baseline_k10": {
            "overall": _finalize_bucket(base_overall, is_baseline=True),
            "by_m": {
                str(m_val): _finalize_bucket(base_by_m[m_val], is_baseline=True)
                for m_val in sorted(base_by_m)
            },
        },
        "sweeps": [
            {
                "min_k": mk,
                "tail_mass_threshold": tau,
                "overall": _finalize_bucket(sweep_overall[(mk, tau)], is_baseline=False),
                "by_m": {
                    str(m_val): _finalize_bucket(
                        sweep_by_m[(mk, tau)][m_val], is_baseline=False
                    )
                    for m_val in sorted(sweep_by_m[(mk, tau)])
                },
            }
            for mk, tau in combos
        ],
    }


def _parse_int_list(raw: str) -> list[int]:
    try:
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer list: {raw!r}") from exc
    if not vals:
        raise argparse.ArgumentTypeError("integer list cannot be empty")
    return vals


def _parse_float_list(raw: str) -> list[float]:
    try:
        vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float list: {raw!r}") from exc
    if not vals:
        raise argparse.ArgumentTypeError("float list cannot be empty")
    return vals


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Confidence-gated top-k offline CPU analyzer for packed MoE router traces."
    )
    p.add_argument("trace", type=Path, help="Path to packed binary router trace.")
    p.add_argument(
        "--min-k",
        type=_parse_int_list,
        default=[6, 7, 8],
        help="Comma-separated minimum k values in 1..10 (default: 6,7,8).",
    )
    p.add_argument(
        "--thresholds",
        type=_parse_float_list,
        default=[0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 1.0],
        help="Comma-separated renormalized tail mass thresholds in [0,1].",
    )
    p.add_argument(
        "--group-size",
        type=int,
        default=4,
        help="Experts-to-tokens work-item slot group size (default: 4).",
    )
    p.add_argument(
        "--n-experts",
        type=int,
        default=512,
        help="Total routed experts per MoE layer (default: 512).",
    )
    p.add_argument(
        "--max-m",
        type=int,
        default=4096,
        help="Maximum valid token batch size M per record (default: 4096).",
    )
    p.add_argument(
        "--order",
        choices=("weight", "rank"),
        default="weight",
        help="Expert ordering before tail pruning: descending weight (default) or trace rank.",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=2,
        help="CPU thread cap (default: 2).",
    )
    p.add_argument(
        "--max-ram-mb",
        type=int,
        default=2048,
        help="Address-space RAM limit in MiB (default: 2048).",
    )
    p.add_argument(
        "--allow-duplicate-keys",
        action="store_true",
        help="Allow duplicate (step, layer) keys in trace.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON file path (default: print to stdout).",
    )
    p.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        apply_resource_limits(args.threads, args.max_ram_mb)
        result = analyze_trace(
            args.trace,
            min_ks=args.min_k,
            thresholds=args.thresholds,
            group_size=args.group_size,
            n_experts=args.n_experts,
            max_m=args.max_m,
            order=args.order,
            allow_duplicate_keys=args.allow_duplicate_keys,
        )
        result["input"]["threads"] = args.threads
        result["input"]["max_ram_mb"] = args.max_ram_mb
    except (TraceValidationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(result, indent=2 if args.pretty else None) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
