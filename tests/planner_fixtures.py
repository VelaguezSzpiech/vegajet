#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate immutable JSON or compare all fields against the CPU C++ probe."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tools" / "vegajet_plan.py"
FIXTURE = ROOT / "tests" / "fixtures" / "planner" / "reference.json"


def generate():
    # Execute the real reference module, not a second implementation of its math.
    ref = runpy.run_path(str(REFERENCE))
    cases = []
    rigs = ["mi50-32", "mi50-16:2", "mi50-32:3", "mi50-32:4",
            "mi50-32:5", "mi50-32:6", "mi50-32:7", "mi50-32:4,mi60:4",
            "pro-vii:2,radeon-vii:1", "mi100:3", "mi25:2",
            "mi50-16:2,mi60:1"]
    for model in ref["MODELS"]:
        for rig in rigs:
            cases.append([model, rig, 128, 40, 32768, .98, .90])
    for ram, bw, ctx, quality, speed in [
        (512, 150, 32768, .98, .90), (0, 40, 8192, .98, .90),
        (128, 150, 65536, .98, .90), (128, 40, 32768, .9999, .90),
        (512, 150, 8192, .90, .90), (128, 40, 32768, .98, 1.0),
        (256, 150, 32768, .98, .90), (512, 150, 32768, .955, .5),
    ]:
        for model in ref["MODELS"]:
            cases.append([model, "mi50-32:3", ram, bw, ctx, quality, speed])
    rows = []
    for args in cases:
        model, rig, *opts = args
        cards = ref["parse_gpus"](rig)
        _, prediction, summary = ref["plan"](model, cards, *opts)
        shares = [ref["GPUS"][c][2] / summary[1] for c in cards]
        expected = {"prediction": prediction, "rig": list(summary), "shares": shares,
                    "accepted": bool(prediction and prediction["speed"] >= opts[-1])}
        rows.append({"args": args, "expected": expected})
    return {"schema": 1, "generator": "tools/vegajet_plan.py",
            "source_sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
            "cases": rows}


def equal(actual, expected, path):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"{path}: keys differ")
        for key in expected:
            equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"{path}: lengths differ")
        for i, (a, e) in enumerate(zip(actual, expected)):
            equal(a, e, f"{path}[{i}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError(f"{path}: {actual!r} != {expected!r}")
    elif actual != expected:
        raise AssertionError(f"{path}: {actual!r} != {expected!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--probe")
    args = parser.parse_args()
    if args.generate:
        data = generate()
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Generated {len(data['cases'])} Python reference fixtures")
        return
    if not args.probe:
        parser.error("--probe or --generate required")
    fixture = json.loads(FIXTURE.read_text())
    # Detect accidental fixture edits and reference drift before comparing C++.
    equal(fixture, generate(), "reference")
    cases = fixture["cases"]
    if len(cases) < 50 or len({tuple(c['args']) for c in cases}) != len(cases):
        raise AssertionError("Need at least 50 unique fixtures")
    counts = {"accepted": 0, "speed_refusal": 0, "no_plan": 0, "pruned": 0, "offloaded": 0}
    probe_env = dict(os.environ)
    probe_env["VEGAJET_PLANNER_HEADROOM_MIB"] = "0"
    for i, case in enumerate(cases):
        result = subprocess.run([args.probe, *map(str, case['args'])], check=True,
                                capture_output=True, text=True, timeout=5, env=probe_env)
        equal(json.loads(result.stdout), case["expected"], f"case[{i}] {case['args']}")
        e = case["expected"]
        counts["accepted" if e["accepted"] else "speed_refusal" if e["prediction"] else "no_plan"] += 1
        if e["prediction"]:
            counts["pruned"] += e["prediction"]["prune"] > 0
            counts["offloaded"] += e["prediction"]["offload"] > 0
    if not all(counts.values()):
        raise AssertionError(f"Missing solver branch coverage: {counts}")
    print(f"PASS: {len(cases)} Python/C++ fixtures; all prediction, rig, share and refusal fields agree (1e-12)")
    print(counts)


if __name__ == "__main__":
    main()
