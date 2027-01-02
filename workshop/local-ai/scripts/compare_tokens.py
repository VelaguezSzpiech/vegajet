#!/usr/bin/env python3
"""Fail-closed Ornith token correctness gate.

Each input directory must contain ``tokens.json`` with schema::

    {"schema": 1, "samples": {"R2": {
      "token_ids": [int, ...], "finish_reason": "stop" | "length" | ...,
      "teacher_forced_top1_ids": [int, ...]  # candidate directory only
    }}}

``token_ids`` are the actual emitted token IDs, captured by the serving engine. For a
cross-engine gate, candidate ``teacher_forced_top1_ids`` must be the candidate's
top-1 predictions while consuming each reference token in teacher-forced mode. It
must have exactly the same length as the reference token sequence. This is distinct
from comparing generated prefixes. Exact mode is for same-engine controls and checks
only emitted token identity; cross-engine mode checks both the 32-token initial
prefix and the teacher-forced agreement threshold. Text, tokenizer re-encoding,
missing finish metadata, or generated-prefix ratios are not accepted as substitutes.

Exit: 0 PASS, 1 evidence/gate FAIL, 2 usage or malformed input.
"""
import argparse
import json
import pathlib
import sys


def load_bundle(directory):
    path = pathlib.Path(directory) / "tokens.json"
    try:
        bundle = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: cannot read valid JSON ({exc})") from exc
    if not isinstance(bundle, dict) or bundle.get("schema") != 1 or not isinstance(bundle.get("samples"), dict):
        raise ValueError(f"{path}: expected schema 1 and a samples object")
    for field in ("model", "tokenizer"):
        if not isinstance(bundle.get(field), dict):
            raise ValueError(f"{path}: missing {field} identity")
    return bundle


def valid_ids(value, label):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label}: token_ids must be a non-empty list")
    if any(type(token) is not int or token < 0 for token in value):
        raise ValueError(f"{label}: token IDs must be non-negative integers")
    return value


def sample(samples, name, label):
    item = samples.get(name)
    if not isinstance(item, dict):
        raise ValueError(f"{label}/{name}: missing sample metadata")
    ids = valid_ids(item.get("token_ids"), f"{label}/{name}")
    finish = item.get("finish_reason")
    if not isinstance(finish, str) or not finish.strip():
        raise ValueError(f"{label}/{name}: missing finish_reason")
    if finish == "length":
        raise ValueError(f"{label}/{name}: finish_reason=length (truncated)")
    return item, ids


def compare(ref_dir, cand_dir, names, min_prefix, min_agree, exact):
    ref, cand = load_bundle(ref_dir), load_bundle(cand_dir)
    failures = []
    rows = []
    # Both directions must describe the same exact model files and tokenizer.
    ref_model = ref["model"]
    cand_model = cand["model"]
    ref_shards = [s.get("sha256") for s in ref_model.get("shards", []) if isinstance(s, dict)]
    cand_shards = [s.get("sha256") for s in cand_model.get("shards", []) if isinstance(s, dict)]
    if not ref_shards or ref_shards != cand_shards or ref_model.get("name") != cand_model.get("name"):
        failures.append("reference/candidate model identities differ or lack shard SHA-256 values")
    if ref["tokenizer"].get("sha256") != cand["tokenizer"].get("sha256"):
        failures.append("reference/candidate tokenizer identities differ")
    for name in names:
        try:
            ritem, rids = sample(ref["samples"], name, "reference")
            citem, cids = sample(cand["samples"], name, "candidate")
        except ValueError as exc:
            failures.append(str(exc))
            continue
        if len(rids) < min_prefix or len(cids) < min_prefix:
            failures.append(f"{name}: sample too short for the gate (reference={len(rids)}, candidate={len(cids)}, minimum={min_prefix})")
            continue
        rcapture = ritem.get("capture")
        ccapture = citem.get("capture")
        if not isinstance(rcapture, dict) or not isinstance(ccapture, dict):
            failures.append(f"{name}: capture provenance is required for both samples")
            continue
        prompt_ref = rcapture.get("prompt_ids")
        prompt_cand = ccapture.get("prompt_ids")
        if not isinstance(prompt_ref, list) or prompt_ref != prompt_cand:
            failures.append(f"{name}: reference/candidate prompt token IDs differ or are missing")
            continue
        first = next((i for i, (r, c) in enumerate(zip(rids, cids)) if r != c), None)
        prefix = min(len(rids), len(cids)) if first is None else first
        if exact:
            if rids != cids:
                failures.append(f"{name}: emitted token IDs are not exactly equal (first difference {first})")
            rows.append((name, len(rids), len(cids), first, None))
            continue
        forced_ref = ccapture.get("forced_reference_ids")
        if forced_ref != rids:
            failures.append(f"{name}: candidate teacher-forced reference IDs do not equal reference token IDs")
            rows.append((name, len(rids), len(cids), first, None))
            continue
        if first is not None and first < min_prefix:
            failures.append(f"{name}: first generated-token divergence {first} < {min_prefix}")
        tf = citem.get("teacher_forced_top1_ids")
        if not isinstance(tf, list) or len(tf) != len(rids):
            failures.append(f"{name}: candidate teacher_forced_top1_ids must contain exactly {len(rids)} predictions")
            rows.append((name, len(rids), len(cids), first, None))
            continue
        if any(type(token) is not int or token < 0 for token in tf):
            failures.append(f"{name}: teacher-forced predictions must be non-negative integer token IDs")
            rows.append((name, len(rids), len(cids), first, None))
            continue
        agree = sum(a == b for a, b in zip(rids, tf)) / len(rids)
        if agree < min_agree:
            failures.append(f"{name}: teacher-forced top-1 agreement {agree:.4f} < {min_agree:.4f}")
        rows.append((name, len(rids), len(cids), first, agree))
    return rows, failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True, help="reference directory containing tokens.json")
    ap.add_argument("--cand", required=True, help="candidate directory containing tokens.json")
    ap.add_argument("--url", default="", help="legacy tokenizer endpoint (does not replace token-ID bundles or teacher-forced evidence)")
    ap.add_argument("--min-prefix", type=int, default=32)
    ap.add_argument("--min-agree", type=float, default=0.90)
    ap.add_argument("--prompts", default="c1,c2,c3,R2")
    ap.add_argument("--exact", action="store_true", help="same-engine control: require emitted IDs to match exactly")
    args = ap.parse_args(argv)
    if args.min_prefix < 0 or not 0 <= args.min_agree <= 1:
        ap.error("min-prefix must be non-negative and min-agree must be between 0 and 1")
    names = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if not names:
        ap.error("at least one sample name is required")
    try:
        rows, failures = compare(args.ref, args.cand, names,
                                 args.min_prefix, args.min_agree, args.exact)
    except ValueError as exc:
        print(f"INVALID EVIDENCE: {exc}")
        return 1
    print(f"{'sample':8} {'ref_n':>7} {'cand_n':>7} {'first_diff':>11} {'teacher_forced_top1':>20}")
    for name, nr, nc, first, agreement in rows:
        print(f"{name:8} {nr:7d} {nc:7d} {str(first):>11} {('n/a' if agreement is None else f'{agreement:.4f}'):>20}")
    if failures:
        print("FAIL")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS (exact emitted token IDs)" if args.exact else
          f"PASS (prefix >= {args.min_prefix}; teacher-forced top-1 >= {args.min_agree:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
