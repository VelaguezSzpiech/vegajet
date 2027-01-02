#!/usr/bin/env python3
"""Bottleneck-table screen analysis.

Per arm (one Strata server load, two request pairs, 96 new tokens on R1, 256 on R2) the comparable
numbers are:
  first96  decode_tps_r1_p1  - first turn of a fresh server (cold prefix, not part of any median)
  short96  decode_tps_r1_p2  - a warm server, short 96-token turn
  long256  median(decode_tps_r2_p1, decode_tps_r2_p2) - 256-token follow-up turns
The A/A noise floor is the largest relative gap between the two 256-token repeats of the same arm,
because those two numbers come from the identical configuration within minutes of each other.

Usage: btnlk_analyze.py [tsv ...]   (default: all results/btnlk-matrix-*.tsv)
"""
import csv
import glob
import json
import statistics
import sys


def arm_numbers(rid):
    m = json.load(open(f"results/runs/{rid}/manifest.json"))
    r = m.get("results") or {}

    def g(k):
        v = r.get(k)
        return float(v) if v is not None else None

    r2 = [g("decode_tps_r2_p1"), g("decode_tps_r2_p2")]
    r2 = [v for v in r2 if v]
    return {
        "status": m.get("status"),
        "first": g("decode_tps_r1_p1"),
        "short": g("decode_tps_r1_p2"),
        "long": statistics.median(r2) if r2 else None,
        "long_lo": min(r2) if r2 else None,
        "long_hi": max(r2) if r2 else None,
        "prefill": g("prefill_tps_r1_p1"),
        "accept": g("mtp_accept_r2_p2"),
        "baseline": m.get("baseline_run") or m.get("baseline"),
    }


def main(paths):
    rows = []
    for p in paths:
        rows += [r for r in csv.reader(open(p), delimiter="\t") if r and len(r) >= 4 and r[3]]
    arms = {r[0]: r[3] for r in rows}
    data = {label: arm_numbers(rid) for label, rid in arms.items()}
    floor = max((d["long_hi"] - d["long_lo"]) / d["long"] for d in data.values()
                if d["long"] and d["long_lo"])
    print(f"# {len(data)} arms; A/A noise floor (widest same-config 256-token repeat gap) = {floor * 100:.1f} %")
    bar = max(5.0, floor * 100)
    print(f"# go/no-go bar = max(5 %, floor) = {bar:.1f} %\n")
    print("| arm | run id | long 256 t/s | same-config gap | short 96 t/s | first turn | prefill | accept | vs baseline | screen |")
    print("|---|---|---:|---|---:|---:|---:|---:|---|---|")
    for label, d in data.items():
        base_label = next((l for l, r in arms.items() if r == d["baseline"]), None)
        b = data.get(base_label) or {}
        delta = (d["long"] - b["long"]) / b["long"] * 100 if b.get("long") and d["long"] else None
        moved = abs(delta) if delta is not None else 0.0
        gate = "-" if delta is None else ("GO" if moved > bar else "no-go")
        fmt = lambda v, p=1: f"{v:.{p}f}" if v else "-"   # noqa: E731
        print(f"| {label} | {arms[label]} | {fmt(d['long'], 2)} | "
              f"{fmt(d['long_lo'])}-{fmt(d['long_hi'])} | {fmt(d['short'])} | {fmt(d['first'])} | "
              f"{fmt(d['prefill'])} | {fmt(d['accept'], 3)} | "
              f"{('%+.1f %%' % delta) if delta is not None else '-'} | {gate} |")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob("results/btnlk-matrix-*.tsv")))
