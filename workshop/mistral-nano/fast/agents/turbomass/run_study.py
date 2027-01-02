#!/usr/bin/env python3
"""Run the full CPU confidence-gated top-k study on all available real traces
and baseline references. Strictly offline, CPU-only, 2 threads, <= 2 GiB RAM.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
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
BENCH_DIR = B_DIR / "bench"
RESULTS_DIR = ROOT / "results"
TRACES_DIR = ROOT / "traces"

sys.path.insert(0, str(ROOT))
from extract_real_traces import compare_f32_streaming, extract_argmax_streaming  # noqa: E402
from turbomass_cli import analyze_trace, apply_resource_limits  # noqa: E402

MIN_KS = [6, 7, 8]
THRESHOLDS = [0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 1.0]


def run_trace_suite(label: str, path: Path, group_size: int, order: str) -> dict[str, Any]:
    res = analyze_trace(
        path,
        min_ks=MIN_KS,
        thresholds=THRESHOLDS,
        group_size=group_size,
        order=order,
    )
    res["input"]["threads"] = 2
    res["input"]["max_ram_mb"] = 2048
    out_path = RESULTS_DIR / f"{label}_g{group_size}_{order}.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def verify_d3_f32_baseline() -> dict[str, Any]:
    """Check whether 249984-routes-w{1,2,3}-d3.f32 are baseline k=10 runs (not counterfactuals)."""
    exact_j2 = BENCH_DIR / "249984-exact-j2.f32"
    frozen_j2 = BENCH_DIR / "249984-frozen-j2.f32"
    exact_truth = extract_argmax_streaming(exact_j2)
    frozen_truth = extract_argmax_streaming(frozen_j2)

    out: dict[str, Any] = {}
    for w in (1, 2, 3):
        name = f"249984-routes-w{w}-d3.f32"
        p = BENCH_DIR / name
        if not p.exists():
            continue
        with p.open("rb") as fh:
            sha = hashlib.file_digest(fh, "sha256").hexdigest()
        out[name] = {
            "sha256": sha,
            "vs_exact_j2": compare_f32_streaming(exact_j2, p, exact_truth),
            "vs_frozen_j2": compare_f32_streaming(frozen_j2, p, frozen_truth),
        }
    return out


def main() -> int:
    apply_resource_limits(threads=2, max_ram_mb=2048)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "d3_w1_m4": BENCH_DIR / "249984-routes-w1-d3.routes",
        "d3_w2_m8": BENCH_DIR / "249984-routes-w2-d3.routes",
        "d3_w3_m12": BENCH_DIR / "249984-routes-w3-d3.routes",
        "route_bin_l10_m4": TRACES_DIR / "layer10_m4.bin",
        "route_bin_l10_m8": TRACES_DIR / "layer10_m8.bin",
        "route_bin_l10_m12": TRACES_DIR / "layer10_m12.bin",
    }

    summary: dict[str, Any] = {
        "datasets": {},
        "d3_f32_baseline_verification": verify_d3_f32_baseline(),
    }

    for label, path in datasets.items():
        if not path.exists():
            raise FileNotFoundError(f"missing trace: {path}")
        summary["datasets"][label] = {}
        for group_size in (4, 8):
            for order in ("weight", "rank"):
                res = run_trace_suite(label, path, group_size=group_size, order=order)
                key = f"g{group_size}_{order}"
                summary["datasets"][label][key] = res

    (RESULTS_DIR / "study_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote", RESULTS_DIR / "study_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
