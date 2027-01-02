#!/usr/bin/env python3
"""Compute unique-expert and grouped work-item cuts from 249984-routes-w{1,2,3}-d3.routes
at caps 0, 50, 80, 100 permille (min_k = 6), matching B/agents/turbomass and P/tools/m5n/m5n_fast_mass.hpp.
"""
import sys

sys.dont_write_bytecode = True

import json
from pathlib import Path
import numpy as np

TURBOMASS_DIR = Path("/srv/dev-bulk/builds/m5n/fast/agents/turbomass")
if str(TURBOMASS_DIR) not in sys.path:
    sys.path.insert(0, str(TURBOMASS_DIR))

from turbomass_cli import analyze_trace, apply_resource_limits, iter_packed_records, _work_items_from_ids  # noqa: E402

BENCH = Path("/srv/dev-bulk/builds/m5n/fast/bench")
OUT_DIR = Path("/srv/dev-bulk/builds/m5n/fast/agents/turboreport")
CAPS = [0, 50, 80, 100]


def fast_mass_tail_exact_counts(path: Path, caps: list[int], group_size: int = 4) -> dict[str, dict]:
    """Simulate exact C++ fast_mass::tail(float*, permille) condition on float32 weights."""
    out = {}
    base_uq = 0
    base_wi = 0
    records = 0
    tokens = 0
    m_vals = set()
    acc = {c: {"edges": 0, "uq": 0, "wi": 0} for c in caps}

    for step, layer, m, ids, weights in iter_packed_records(path):
        records += 1
        tokens += m
        m_vals.add(m)
        buq, bwi = _work_items_from_ids(ids.ravel(), group_size)
        base_uq += buq
        base_wi += bwi

        # Match fast_mass::tail exactly: float32 weights sorted descending, double total/kept.
        w_f32 = weights.astype(np.float32)
        for c in caps:
            kept_flat = []
            for row_i in range(m):
                w = w_f32[row_i]
                # insertion sort descending: w[p[j-1]] < w[i]
                order = sorted(range(10), key=lambda idx: -float(w[idx]))
                total = sum(float(w[idx]) for idx in range(10))
                kept = total
                n = 10
                while n > 6 and (total - kept + float(w[order[n - 1]])) * 1000.0 <= total * c:
                    n -= 1
                    kept -= float(w[order[n]])
                kept_flat.append(ids[row_i, order[:n]])
            flat = np.concatenate(kept_flat)
            uq, wi = _work_items_from_ids(flat, group_size)
            acc[c]["edges"] += int(flat.size)
            acc[c]["uq"] += uq
            acc[c]["wi"] += wi

    for c in caps:
        out[str(c)] = {
            "records": records,
            "tokens": tokens,
            "m_values": sorted(m_vals),
            "mean_k": acc[c]["edges"] / tokens,
            "unique_experts_total": acc[c]["uq"],
            "baseline_unique_experts_total": base_uq,
            "unique_cut_pct": 100.0 * (1.0 - acc[c]["uq"] / base_uq),
            "work_items_total": acc[c]["wi"],
            "baseline_work_items_total": base_wi,
            "work_items_cut_pct": 100.0 * (1.0 - acc[c]["wi"] / base_wi),
            "edges_cut_pct": 100.0 * (1.0 - acc[c]["edges"] / (tokens * 10)),
        }
    return out


def main() -> int:
    apply_resource_limits(threads=2, max_ram_mb=2048)
    thresholds = [c / 1000.0 for c in CAPS]
    files = [
        ("M4", BENCH / "249984-routes-w1-d3.routes"),
        ("M8", BENCH / "249984-routes-w2-d3.routes"),
        ("M12", BENCH / "249984-routes-w3-d3.routes"),
    ]
    report = {"caps_permille": CAPS, "min_k": 6, "group_size": 4, "datasets": {}}

    for label, path in files:
        cli_res = analyze_trace(
            path,
            min_ks=[6],
            thresholds=thresholds,
            group_size=4,
            order="weight",
        )
        exact_res = fast_mass_tail_exact_counts(path, CAPS, group_size=4)
        report["datasets"][label] = {
            "path": str(path),
            "turbomass_cli": cli_res,
            "cpp_fast_mass_exact": exact_res,
        }

    out_json = OUT_DIR / "routes_cuts_m4_m8_m12.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Print clean comparison table
    print(f"{'M':<4} {'Cap':>5} {'MeanK':>7} {'BaseUq':>8} {'KeptUq':>8} {'UqCut%':>8} {'BaseGrp4':>9} {'KeptGrp4':>9} {'GrpCut%':>8} {'CLIMatch':>9}")
    for label, _ in files:
        ds = report["datasets"][label]
        cli = ds["turbomass_cli"]
        exact = ds["cpp_fast_mass_exact"]
        for cap, sweep in zip(CAPS, cli["sweeps"]):
            ov = sweep["overall"]
            ex = exact[str(cap)]
            cli_uq = ov["unique_experts_total"]
            cli_wi = ov["work_items_total"]
            match = (cli_uq == ex["unique_experts_total"] and cli_wi == ex["work_items_total"])
            print(
                f"{label:<4} {cap:>5} {ex['mean_k']:>7.4f} "
                f"{ex['baseline_unique_experts_total']:>8d} {ex['unique_experts_total']:>8d} {ex['unique_cut_pct']:>7.2f}% "
                f"{ex['baseline_work_items_total']:>9d} {ex['work_items_total']:>9d} {ex['work_items_cut_pct']:>7.2f}% "
                f"{str(match):>9}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
