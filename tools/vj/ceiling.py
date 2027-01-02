#!/usr/bin/env python3
"""ceiling.py: 5-minute ceiling-ablation & roofline gate before writing a new kernel.

Prevents burning GPU runs on <0.35 ms single-kernel tweaks at the diminishing-returns knee.
Computes theoretical memory floor (bytes / bw_gbs) and evaluates whether a target bucket
is worth >= min_gain_ms (default 0.5 ms) on the 3-card critical path.

Usage:
  vj ceiling --bytes 1073741824 --bw-gbs 2520 --measured-ms 0.85 --layers 40
  vj ceiling --base-ms 12.40 --stub-ms 11.75 --min-gain-ms 0.5 --json
"""
from __future__ import annotations

import argparse
import json
import sys


def evaluate_ceiling(
    *,
    base_ms: float | None = None,
    stub_ms: float | None = None,
    bytes_read: float | None = None,
    bw_gbs: float = 2520.0,
    measured_ms: float | None = None,
    layers: int = 1,
    min_gain_ms: float = 0.5,
    knee_ms: float = 0.35,
) -> dict:
    """Evaluate whether a target optimization bucket clears the critical-path ceiling bar."""
    out: dict = {
        "min_gain_ms": min_gain_ms,
        "knee_ms": knee_ms,
        "layers": layers,
        "bw_gbs": bw_gbs,
    }

    if base_ms is not None and stub_ms is not None:
        if base_ms <= 0 or stub_ms < 0:
            raise ValueError("base_ms must be > 0 and stub_ms >= 0")
        gain_ms = base_ms - stub_ms
        speedup_pct = 100.0 * gain_ms / base_ms
        out.update(
            mode="silicon_stub",
            base_ms=round(base_ms, 4),
            stub_ms=round(stub_ms, 4),
            ceiling_gain_ms=round(gain_ms, 4),
            ceiling_speedup_pct=round(speedup_pct, 2),
        )
    elif bytes_read is not None and measured_ms is not None:
        if bytes_read < 0 or bw_gbs <= 0 or measured_ms <= 0:
            raise ValueError("bytes_read >= 0, bw_gbs > 0, measured_ms > 0 required")
        floor_per_layer_ms = (bytes_read / (bw_gbs * 1e9)) * 1000.0
        total_floor_ms = floor_per_layer_ms * layers
        total_measured_ms = measured_ms * layers
        gain_ms = max(0.0, total_measured_ms - total_floor_ms)
        efficiency_pct = min(100.0, 100.0 * total_floor_ms / total_measured_ms)
        out.update(
            mode="roofline",
            bytes_per_layer=int(bytes_read),
            floor_total_ms=round(total_floor_ms, 4),
            measured_total_ms=round(total_measured_ms, 4),
            efficiency_pct=round(efficiency_pct, 2),
            ceiling_gain_ms=round(gain_ms, 4),
        )
    else:
        raise ValueError("Provide either (--base-ms & --stub-ms) or (--bytes & --measured-ms)")

    g = out["ceiling_gain_ms"]
    if g >= min_gain_ms:
        verdict = "GO"
        reason = f"Target bucket ceiling {g:.3f} ms >= {min_gain_ms:.3f} ms bar."
    elif g >= knee_ms:
        verdict = "MARGINAL"
        reason = (
            f"Target bucket ceiling {g:.3f} ms is below {min_gain_ms:.3f} ms bar "
            f"(only pursue if trivial / <1h)."
        )
    else:
        verdict = "STOP_DIMINISHING_RETURNS"
        reason = (
            f"Target bucket ceiling {g:.3f} ms < {knee_ms:.3f} ms diminishing-returns knee; "
            "stop single-kernel grinding and target an architectural barrier instead."
        )
    out["verdict"] = verdict
    out["reason"] = reason
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-minute ceiling ablation & roofline gate")
    ap.add_argument("--base-ms", type=float, default=None, help="Measured baseline step time (ms)")
    ap.add_argument("--stub-ms", type=float, default=None, help="Measured ceiling-stub step time (ms)")
    ap.add_argument("--bytes", type=float, default=None, help="Bytes read per layer (roofline mode)")
    ap.add_argument("--bw-gbs", type=float, default=2520.0, help="Aggregate HBM2 bandwidth (GB/s; 3x MI50 = 2520)")
    ap.add_argument("--measured-ms", type=float, default=None, help="Measured per-layer time (ms)")
    ap.add_argument("--layers", type=int, default=1, help="Number of layers on critical path")
    ap.add_argument("--min-gain-ms", type=float, default=0.5, help="Minimum worthwhile critical-path gain (ms)")
    ap.add_argument("--knee-ms", type=float, default=0.35, help="Diminishing-returns knee (ms)")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    a = ap.parse_args(argv)

    res = evaluate_ceiling(
        base_ms=a.base_ms,
        stub_ms=a.stub_ms,
        bytes_read=a.bytes,
        bw_gbs=a.bw_gbs,
        measured_ms=a.measured_ms,
        layers=a.layers,
        min_gain_ms=a.min_gain_ms,
        knee_ms=a.knee_ms,
    )
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"[{res['verdict']}] ceiling_gain={res['ceiling_gain_ms']:.3f} ms — {res['reason']}")
    return 0 if res["verdict"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
