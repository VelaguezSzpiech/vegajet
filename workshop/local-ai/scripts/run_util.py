#!/usr/bin/env python3
"""Summarise one results/runs/<id>/ directory: decode-window utilisation and achieved bandwidth.

Answers the only two questions that separate an instruction-bound decode from a memory-bound one:
how much of the card's compute is busy, and how much of its HBM bandwidth is actually being used.

    run_util.py results/runs/<id> [--bytes-per-token GB] [--peak-gbs 911.3]

`--bytes-per-token` is the model's per-token weight traffic (plus KV when the run has a populated
context). It is compared against the measured peak (`run/bench/bwm2`), and against the `umc_pct`
counter, which on this card reads close to the same percentage — the agreement is the cross-check.

Loaded window: samples with busy >= 90 % OR power >= 40 W. Samples below both are DPM transitions
(the card idles at mclk 350 MHz) and are counted separately, never mixed into the medians.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
from pathlib import Path


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--bytes-per-token", type=float, default=None, help="GB moved per generated token")
    ap.add_argument("--peak-gbs", type=float, default=911.3, help="measured peak read bandwidth")
    ap.add_argument("--gpu", default="amd0")
    a = ap.parse_args()

    tel = a.run / "telemetry.csv"
    if not tel.exists():
        print(f"{a.run}: no telemetry.csv")
        return 1
    rows = list(csv.DictReader(tel.open()))
    g = lambda r, k: num(r.get(f"{a.gpu}_{k}"))

    loaded = [r for r in rows if (g(r, "busy_pct") or 0) >= 90 or (g(r, "power_w") or 0) >= 40]
    idle = [r for r in rows if r not in loaded]

    def stats(rs, key):
        v = [g(r, key) for r in rs]
        v = [x for x in v if x is not None]
        return (len(v), min(v), st.median(v), max(v)) if v else (0, 0, 0, 0)

    print(f"run: {a.run.name}")
    mf = a.run / "manifest.json"
    if mf.exists():
        m = json.loads(mf.read_text())
        print(f"  purpose: {m.get('purpose')}")
        print(f"  status:  {m.get('status')}   cap at start: {m.get('power_cap_w_at_start')}")
    log = a.run / "output.log"
    tps = None
    if log.exists():
        hits = [float(x) for x in re.findall(r'"avg_ts":\s*([0-9.]+)', log.read_text())]
        tps = hits[0] if hits else None
    print(f"  samples: {len(rows)}  loaded: {len(loaded)}  transitions: {len(idle)}")
    print(f"  decode t/s (llama-bench avg_ts): {tps}")

    print(f"\n  {'counter':<22}{'n':>4}{'min':>8}{'median':>9}{'max':>8}   (loaded window only)")
    for key in ("gfx_act_pct", "umc_pct", "busy_pct", "power_w", "sclk_mhz", "mclk_mhz", "junction_c"):
        n, lo, med, hi = stats(loaded, key)
        print(f"  {key:<22}{n:>4}{lo:>8.0f}{med:>9.0f}{hi:>8.0f}")

    if a.bytes_per_token and tps:
        gbs = a.bytes_per_token * tps
        umc = stats(loaded, "umc_pct")[2]
        print(f"\n  achieved   {gbs:8.1f} GB/s = {100 * gbs / a.peak_gbs:5.1f} % of the measured {a.peak_gbs} GB/s peak")
        print(f"  umc_pct    {umc:8.1f} %   (independent counter; agreement within ~1-2 points validates both)")
        print(f"  => {'memory has headroom: the limit is elsewhere' if umc < 40 else 'HBM is the limit'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
