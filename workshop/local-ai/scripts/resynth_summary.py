#!/usr/bin/env python3
"""Rebuild a missing <prefix>.summary.json from a harness telemetry CSV.

Why: scripts/mi50-flash-test.py writes the summary as its final statement
(line ~180). If the process is interrupted after the server stops, the run is
complete but the summary is absent -- and scripts/cold_start_pair.py then
reports "MISSING ARTIFACTS" and exits 1, discarding a valid measurement
(observed 2026-11-08 on the F48 MTP arm: 398 samples, 3 turns, decode 29.6 t/s).

The CSV carries every input the summary needs (per-second peaks, clocks, fan,
VRAM), so the summary is reconstructible without re-running the GPU.

Usage:
  scripts/resynth_summary.py results/flash-...-coldstart-mtp.csv \
      [--outcome completed] [--log results/flash-...-coldstart-mtp.log] [--write]

Without --write it prints the derived summary and changes nothing.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics
import sys

PEAK_KEYS = ["edge_c", "junction_c", "hbm_c", "power_w", "vram_mib"]
NV_KEYS = ["nv_temp_c", "nv_power_w", "nv_vram_mib", "nv_core_mhz", "nv_mem_mhz", "nv_busy_pct"]
# A clock sample counts as "loaded" when the card was actually working.
LOADED_BUSY_PCT = 50.0


def num(v: str):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f


def median_range(vals: list[float]) -> list[float]:
    if not vals:
        return []
    return [min(vals), statistics.median(vals), max(vals)]


def build(csv_path: pathlib.Path, outcome: str, turns: int | None) -> dict:
    with csv_path.open(newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{csv_path}: no telemetry rows")
    loaded = [r for r in rows if (num(r.get("busy_pct")) or 0.0) >= LOADED_BUSY_PCT]
    if not loaded:  # never fall back to an empty clock range
        loaded = rows
    summary: dict = {
        "label": csv_path.name.split("-", 2)[-1].rsplit(".", 1)[0],
        "synthesized": True,
        "synth_source": str(csv_path),
        "synth_note": "rebuilt from telemetry CSV; the harness's own summary write was lost",
        "outcome": outcome,
        "samples": len(rows),
        "turns_completed": turns,
        "peaks": {},
        "fan_modes": sorted({r.get("fan_mode", "") for r in rows if r.get("fan_mode")}),
        "fan_rpm_range": [],
        "loaded_clock_ranges": {},
        "evidence_prefix": str(csv_path.with_suffix("")),
    }
    for k in PEAK_KEYS:
        vals = [v for v in (num(r.get(k)) for r in rows) if v is not None]
        if vals:
            summary["peaks"][k] = max(vals)
    for k in NV_KEYS:
        vals = [v for v in (num(r.get(k)) for r in rows) if v is not None]
        if vals:
            summary.setdefault("nvidia_peaks", {})[k] = max(vals)
    rpm = [v for v in (num(r.get("fan_rpm")) for r in rows) if v is not None]
    if rpm:
        summary["fan_rpm_range"] = [min(rpm), max(rpm)]
    for k in ("sclk_mhz", "mclk_mhz"):
        summary["loaded_clock_ranges"][k] = median_range(
            [v for v in (num(r.get(k)) for r in loaded) if v is not None]
        )
    return summary


def turns_from_log(log_path: pathlib.Path | None) -> int | None:
    if not log_path or not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    # each finished request prints one 'eval time = ... / N tokens' summary
    return text.count("eval time = ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=pathlib.Path)
    ap.add_argument("--outcome", default="completed")
    ap.add_argument("--log", type=pathlib.Path)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    if not a.csv.exists():
        raise SystemExit(f"no such CSV: {a.csv}")
    summary = build(a.csv, a.outcome, turns_from_log(a.log))
    text = json.dumps(summary, indent=2) + "\n"
    print(text, end="")
    if a.write:
        out = a.csv.with_suffix("").with_suffix(".summary.json")
        out.write_text(text, encoding="utf-8")
        print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
