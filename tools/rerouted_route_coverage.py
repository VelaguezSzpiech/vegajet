#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Inspect ID-only TP routing captures: no weights, pruning masks, rerouting or quality predictions."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_routes(path, names, experts, k, tp):
    required = set("trace batch layer card rows distinct picks busiest route".split())
    cases, found, signed, audit = {}, set(), {}, Counter()
    # Read a stable snapshot and retain only anonymous routing IDs and grouping fields.
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames and required <= set(reader.fieldnames), "not an ID-bearing MRI routing CSV")
        for r in reader:
            name = r["trace"]
            if name not in names:
                continue
            try:
                found.add(name)
                batch, layer, card, n, distinct, picks, busiest = (
                    int(r[key]) for key in ("batch", "layer", "card", "rows", "distinct", "picks", "busiest"))
                require(batch >= 0 and 0 <= card < tp and n > 0, "invalid dimensions or card")
                routes = tuple(tuple(int(i) for i in row.split()) for row in r["route"].split("|"))
                require(len(routes) == n and all(len(row) == k and len(set(row)) == k for row in routes),
                        "incomplete or duplicate expert picks in a token")
                counts = Counter(e for row in routes for e in row)
                require(min(counts) >= 0 and max(counts) < experts, "expert ID out of range")
                require((len(counts), sum(counts.values()), max(counts.values())) == (distinct, picks, busiest),
                        "routing IDs disagree with MRI counters")
                key = name, batch, layer
                if key not in signed:
                    signed[key] = (set(), routes)
                ranks, first = signed[key]
                require(card not in ranks and first == routes, "duplicate card or divergent TP routes")
                ranks.add(card)
                audit["rank_records"] += 1
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"MRI row {reader.line_num}: {exc}") from exc
    require(found == set(names), "one or more requested traces not found")
    for (name, batch, layer), (ranks, route) in signed.items():
        require(len(ranks) == tp, "incomplete TP rank set")
        if layer < 0:  # Negative layer IDs (e.g. draft head) are not backbone layers.
            audit["excluded_negative_layer_groups"] += 1
        else:
            cases[name, batch, layer] = route
            audit["backbone_groups"] += 1
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "routing CSV changed during audit")
    return cases, dict(audit), digest


def counts_for(cases, names):
    layers = defaultdict(Counter)
    for (name, _, layer), routes in cases.items():
        if name in names:
            layers[layer].update(i for row in routes for i in row)
    return layers


def sensitivity(train, test, experts, cut):
    """Tight bounds on held-out *original picks* hit by any frequency-optimal cut.

    A single tied expert choice applies to every row in this layer. No
    independence assumption or replacement route is needed. Never select a
    mask using held-out counts: extrema are a diagnostic, not candidates.
    """
    required = sorted(train[i] for i in range(experts))[cut - 1]
    always = [i for i in range(experts) if train[i] < required]
    tied = [i for i in range(experts) if train[i] == required]
    choose = cut - len(always)
    tied_test = sorted(test[i] for i in tied)
    fixed = sum(test[i] for i in always)
    return (fixed + sum(tied_test[:choose]), fixed + sum(tied_test[-choose:]), choose < len(tied))


def screen(path, experts, k, tp, calibration, heldout, rates):
    require(0 < k < experts and tp > 0, "invalid expert count, top-k or TP size")
    require(calibration and heldout and not set(calibration) & set(heldout), "supply disjoint calibration/heldout traces")
    require(len(set(calibration)) == len(calibration) and len(set(heldout)) == len(heldout),
            "duplicate trace name")
    require(rates and len(set(rates)) == len(rates) and all(0 < r <= 30 for r in rates),
            "require unique pruning percentages from 1 to 30")
    require(all(0 < experts * r // 100 <= experts - k for r in rates), "budget rounds to zero or breaks top-k")
    cases, audit, digest = read_routes(path, set(calibration) | set(heldout), experts, k, tp)
    train = counts_for(cases, calibration)
    require(train, "no backbone calibration routes")
    def observed(name):
        return {layer for case, _, layer in cases if case == name}
    require(all(observed(name) == set(train) for name in calibration + heldout),
            "mismatched or missing backbone layer coverage across traces")
    result = {}
    for name in heldout:
        test = counts_for(cases, [name])
        counts = [len(set(i for row in rs for i in row)) for (t, _, _), rs in cases.items() if t == name]
        original = sum(sum(c.values()) for c in test.values())
        bounds = []
        for r in rates:
            cut = experts * r // 100
            v = [sensitivity(train[l], test[l], experts, cut) for l in train]
            bounds.append({"drop_percent": r, "drop_per_layer": cut,
                           "cutoff_tied_layers": sum(o[2] for o in v),
                           "original_picks_hit_min": sum(o[0] for o in v),
                           "original_picks_hit_max": sum(o[1] for o in v)})
        result[name] = {"backbone_groups": len(counts), "original_picks": original,
                        "original_union_mean": sum(counts)/len(counts), "original_union_max": max(counts),
                        "cut_sensitivity": bounds}
    coverage = [len(c) for c in train.values()]
    return {"scope": "ID-only coverage; no output, candidate union, latency or quality prediction",
            "mri_sha256": digest, "tp": tp, "expert_count": experts, "top_k": k,
            "calibration_traces": sorted(calibration), "backbone_layers": len(train),
            "calibration_seen_experts_per_layer": {"min": min(coverage), "max": max(coverage)},
            "validated_records": audit, "heldout": result}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mri_csv", type=Path)
    p.add_argument("--expert-count", type=int, required=True)
    p.add_argument("--top-k", type=int, required=True)
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("--calibration-trace", action="append", required=True)
    p.add_argument("--heldout-trace", action="append", required=True)
    p.add_argument("--drop-percent", type=int, nargs="+", default=[10, 20, 30])
    a = p.parse_args(argv)
    try:
        data = screen(a.mri_csv, a.expert_count, a.top_k, a.tp, a.calibration_trace, a.heldout_trace, a.drop_percent)
        print(json.dumps(data, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, csv.Error) as exc:
        print(f"routing coverage: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
