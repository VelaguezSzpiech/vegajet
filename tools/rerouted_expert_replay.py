#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only, layer-local pruning replay. See docs/kb/rerouted-expert-replay.md.

Input is JSONL from a frozen teacher capture, with ranked eligible expert IDs,
pre-renormalization gates and expert output vectors for one layer. This tool
never creates model weights, claims end-to-end equivalence or accesses a GPU.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path, expert_count, top_k):
    width = None
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                split = row["split"]
                batch = row["batch"]
                weight = float(row.get("token_weight", 1))
                require(split in ("calibration", "heldout"), "invalid split")
                require(isinstance(batch, (str, int)) and not isinstance(batch, bool), "invalid batch")
                require(math.isfinite(weight) and weight > 0, "invalid token weight")
                candidates = row["candidates"]
                ids = [c["expert"] for c in candidates]
                require(len(ids) >= top_k and len(set(ids)) == len(ids), "short/duplicate ranks")
                require(all(type(e) is int and 0 <= e < expert_count for e in ids), "expert ID out of range")
                gates = np.asarray([c["gate"] for c in candidates], dtype=np.float64)
                values = np.asarray([c["output"] for c in candidates], dtype=np.float64)
                require(gates.shape == (len(ids),) and np.all(np.isfinite(gates)) and np.all(gates > 0),
                        "gates must be finite and positive")
                require(values.ndim == 2 and values.shape[0] == len(ids) and values.shape[1] > 0
                        and np.all(np.isfinite(values)), "invalid output vectors")
                if width is None:
                    width = values.shape[1]
                require(values.shape[1] == width, "inconsistent output width")
                cohort = row.get("cohort")
                source = row.get("source_id")
                for name, value in (("cohort", cohort), ("source_id", source)):
                    require(value is None or (isinstance(value, str) and value.strip()),
                            f"invalid {name}")
                yield split, batch, weight, ids, gates, values, cohort, source
            except (TypeError, KeyError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid capture at row {i}: {exc}") from exc


def combine(gates, values, rank):
    g = gates[rank]
    # Stable gate renormalization preserves the teacher's routing weights.
    g = g / g.max()
    return (g / g.sum()) @ values[rank]


def saliency(path, expert_count, top_k, strict_sources=False):
    scores = np.zeros(expert_count)
    splits = set()
    owners = {}
    for split, _, w, ids, gates, values, cohort, source in rows(path, expert_count, top_k):
        if strict_sources:
            require(cohort and source, "a screened capture requires cohort and source_id on every row")
        if source is not None:
            require(owners.setdefault(source, (split, cohort)) == (split, cohort),
                    "source_id reused across calibration/heldout or cohorts")
        splits.add(split)
        if split != "calibration":
            continue
        selected = gates[:top_k] / gates[:top_k].max()
        selected /= selected.sum()
        for e, value in zip(ids[:top_k], w * selected * np.linalg.norm(values[:top_k], axis=1)):
            scores[e] += value
    require(splits == {"calibration", "heldout"}, "capture needs both calibration and heldout rows")
    require(np.all(np.isfinite(scores)), "non-finite saliency")
    return scores


class Stats:
    def __init__(self):
        self.rows = 0
        self.unsupported = 0
        self.err = 0.0
        self.ref = 0.0
        self.batches = {}
        self.reference_batches = {}

    def add(self, batch, weight, ids, reference, chosen, output, top_k):
        self.rows += 1
        self.reference_batches.setdefault(batch, set()).update(ids[:top_k])
        if chosen is None:
            self.unsupported += 1
            return
        self.batches.setdefault(batch, set()).update(ids[i] for i in chosen)
        self.err += weight * float(np.dot(output - reference, output - reference))
        self.ref += weight * float(np.dot(reference, reference))

    def result(self):
        require(math.isfinite(self.err) and math.isfinite(self.ref), "non-finite accumulated error")
        complete = self.unsupported == 0 and self.rows > 0 and self.ref > 0
        reference_counts = [len(v) for v in self.reference_batches.values()]
        counts = [len(v) for v in self.batches.values()] if complete else []
        return {"rows": self.rows, "unsupported_rows": self.unsupported, "complete": complete,
                "relative_l2": math.sqrt(self.err / self.ref) if complete else None,
                "reference_union_mean": sum(reference_counts) / len(reference_counts) if reference_counts else None,
                "reference_union_max": max(reference_counts, default=None),
                "candidate_union_mean": sum(counts) / len(counts) if counts else None,
                "candidate_union_max": max(counts, default=None)}


def evaluate(path, expert_count, top_k, masks, calibration_only=False, stratify=False):
    stats = [{split: Stats() for split in ("calibration", "heldout")} for _ in masks]
    by_cohort = [{} for _ in masks]
    for split, batch, weight, ids, gates, values, cohort, source in rows(path, expert_count, top_k):
        if calibration_only and split != "calibration":
            continue
        reference = combine(gates, values, list(range(top_k)))
        for keep, accum, strata in zip(masks, stats, by_cohort):
            rank = [i for i, expert in enumerate(ids) if expert in keep][:top_k]
            # Do not fake a result by renormalizing fewer than top-k experts.
            chosen = rank if len(rank) == top_k else None
            output = combine(gates, values, rank) if chosen is not None else None
            accum[split].add(batch, weight, ids, reference, chosen, output, top_k)
            if stratify and split == "heldout":
                if cohort not in strata:
                    strata[cohort] = Stats(), set()
                sub, sources = strata[cohort]
                sources.add(source)
                sub.add(batch, weight, ids, reference, chosen, output, top_k)
    results = [{split: item.result() for split, item in accum.items()} for accum in stats]
    if stratify:
        for report, strata in zip(results, by_cohort):
            report["heldout_by_cohort"] = {
                name: dict(sub.result(), independent_sources=len(sources))
                for name, (sub, sources) in sorted(strata.items())}
    return results


def objective(result):
    c = result["calibration"]
    return c["relative_l2"] if c["complete"] else math.inf


def replay(path, expert_count, top_k, percentages, pins=(), swap_width=4, passes=1, initial_keep=None,
           required_cohorts=(), max_layer_error=None, min_sources=3):
    require(type(expert_count) is int and type(top_k) is int and 1 <= top_k < expert_count, "invalid expert count/top-k")
    pins = set(pins)
    require(all(type(e) is int and 0 <= e < expert_count for e in pins), "invalid pin")
    require(1 <= swap_width <= 8 and 0 <= passes <= 3, "swap_width must be 1..8; passes 0..3")
    require(all(type(p) is int and 1 <= p <= 30 for p in percentages), "pruning must be 1..30 percent")
    require(len(percentages) > 0 and len(set(percentages)) == len(percentages), "duplicate or empty pruning rates")
    # No automatic pass by default. Threshold is layer reconstruction (not logits KL).
    strict = max_layer_error is not None
    require(strict == bool(required_cohorts), "specify both required cohorts and max heldout relative L2")
    require(not strict or (math.isfinite(max_layer_error) and max_layer_error >= 0), "invalid layer threshold")
    require(type(min_sources) is int and min_sources >= 1, "invalid minimum independent sources")
    require(len(required_cohorts) == len(set(required_cohorts))
            and all(isinstance(v, str) and v.strip() for v in required_cohorts), "invalid required cohorts")
    scores = saliency(path, expert_count, top_k, strict_sources=strict)
    universe = set(range(expert_count))
    base = universe if initial_keep is None else set(initial_keep)
    require(len(base) >= top_k and base <= universe and pins <= base, "invalid initial keep set")
    # The reference remains the original top-k from the full teacher capture.
    ranking = sorted(base, key=lambda e: (-scores[e], e))
    initial = evaluate(path, expert_count, top_k, [base])[0]
    results = []
    for percent in percentages:
        count = len(base) - len(base) * percent // 100
        require(count >= max(top_k, len(pins)), "requested budget would remove a pin or break top-k")
        keep = pins | set([e for e in ranking if e not in pins][:count - len(pins)])
        before = set(keep)
        best = evaluate(path, expert_count, top_k, [keep], calibration_only=True)[0]
        accepted = []
        for _ in range(passes):
            # Bounded deterministic candidate neighborhood. Unlike exhaustive PURGE,
            # this is a replay screen restricted to exact native rank-fill candidates.
            dropped = [e for e in ranking if e not in keep][:swap_width]
            removable = [e for e in reversed(ranking) if e in keep and e not in pins][:swap_width]
            swaps = [(remove, add) for remove in removable for add in dropped]
            if not swaps:
                break
            masks = [(keep - {remove}) | {add} for remove, add in swaps]
            tested = evaluate(path, expert_count, top_k, masks, calibration_only=True)
            index = min(range(len(swaps)), key=lambda i: (objective(tested[i]), swaps[i]))
            if objective(tested[index]) >= objective(best):
                break
            remove, add = swaps[index]
            keep, best = masks[index], tested[index]
            accepted.append({"removed": remove, "restored": add})
        baseline, refined = evaluate(path, expert_count, top_k, [before, keep], stratify=strict)
        gate = {"status": "not_assessed"}
        if strict:
            groups = refined["heldout_by_cohort"]
            # Check all observed cohorts too: a caller cannot hide a poor domain
            # simply by failing to name it. Never feed stratified results into selection.
            missing = sorted(set(required_cohorts) - set(groups))
            failed = sorted(name for name, g in groups.items()
                            if not g["complete"] or g["independent_sources"] < min_sources
                            or g["relative_l2"] > max_layer_error)
            eligible = not (missing or failed) and refined["calibration"]["complete"]
            gate = {"status": "pass_layer_only" if eligible else "reject", "missing_cohorts": missing,
                    "failed_cohorts": failed, "max_heldout_relative_l2": max_layer_error,
                    "min_independent_sources_per_cohort": min_sources}
        results.append({"requested_drop_percent": percent, "actual_drop_count": len(base) - count,
                        "kept_count": count, "baseline_keep": sorted(before), "refined_keep": sorted(keep),
                        "accepted_swaps": accepted, "baseline": baseline, "refined": refined, "heldout_screen": gate})
    return {"scope": "layer-local reconstruction and per-batch expert union; not model quality or latency",
            "expert_count": expert_count, "top_k": top_k, "initial_count": len(base), "pins": sorted(pins), "initial": initial,
            "results": results}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--expert-count", type=int, required=True)
    p.add_argument("--top-k", type=int, required=True)
    p.add_argument("--drop-percent", type=int, nargs="+", default=[10, 20, 30])
    p.add_argument("--pin", type=int, action="append", default=[])
    p.add_argument("--initial-keep", type=Path, help="JSON array of existing retained IDs; omit for full layer")
    p.add_argument("--swap-width", type=int, default=4)
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--require-cohort", action="append", default=[], help="frozen held-out domain, repeatable")
    p.add_argument("--max-heldout-relative-l2", type=float, help="predeclared layer output error cap for every cohort")
    p.add_argument("--min-sources-per-cohort", type=int, default=3, help="minimum distinct held-out source IDs per cohort")
    args = p.parse_args(argv)
    try:
        initial = json.loads(args.initial_keep.read_text()) if args.initial_keep else None
        if initial is not None:
            require(isinstance(initial, list) and all(type(e) is int for e in initial)
                    and len(initial) == len(set(initial)), "initial-keep must be a unique ID array")
        with args.trace.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        result = replay(args.trace, args.expert_count, args.top_k, args.drop_percent,
                        args.pin, args.swap_width, args.passes, initial, args.require_cohort,
                        args.max_heldout_relative_l2, args.min_sources_per_cohort)
        # Provenance only; never export activations, prompts, token IDs or local paths.
        with args.trace.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "capture changed during replay")
        result["capture_sha256"] = digest
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(any(r["heldout_screen"]["status"] == "reject" for r in result["results"]))
    except (OSError, ValueError, TypeError) as exc:
        print(f"rerouted replay: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
