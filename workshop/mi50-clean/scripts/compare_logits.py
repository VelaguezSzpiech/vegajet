#!/usr/bin/env python3
"""
Tier 1 vs Tier 2 Deterministic Logit Parity & Numerical Equivalence Verifier.
Compares:
  1. Tier 2 bare-metal /dev/kfd AQL TP=N output vector (or logits) against exact CPU reference / Tier 1 logits.
  2. Computes max_abs_diff, mean_abs_diff, RMSE, cosine similarity, top-1/top-5 token agreement, and SHA-256 digest.
"""
import argparse
import hashlib
import json
import math
import struct
import sys


def load_f32_vec(path):
    if path.endswith(".json"):
        data = json.load(open(path))
        if isinstance(data, dict) and "logits" in data:
            return [float(x) for x in data["logits"]], data
        return [float(x) for x in data], {}
    raw = open(path, "rb").read()
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw[: n * 4])), {}


def topk_indices(vec, k=5):
    return [i for i, _ in sorted(enumerate(vec), key=lambda kv: kv[1], reverse=True)[:k]]


def main():
    ap = argparse.ArgumentParser(description="Compare Tier 1 vs Tier 2 logits/outputs for numerical parity")
    ap.add_argument("--ref", required=True, help="Reference (Tier 1 / CPU FP32) logits (.bin float32 or .json)")
    ap.add_argument("--cand", required=True, help="Candidate (Tier 2 /dev/kfd AQL) logits (.bin float32 or .json)")
    ap.add_argument("--min-cosine", type=float, default=0.999, help="Minimum cosine similarity threshold")
    ap.add_argument("--max-diff", type=float, default=5e-2, help="Maximum allowed absolute difference")
    ap.add_argument("--require-top1", action="store_true", help="Require exact top-1 argmax agreement")
    ap.add_argument("--out", default="", help="Optional JSON output report path")
    args = ap.parse_args()

    ref, ref_meta = load_f32_vec(args.ref)
    cand, cand_meta = load_f32_vec(args.cand)
    if len(ref) != len(cand) or len(ref) == 0:
        print(f"FAIL: vector length mismatch ref={len(ref)} cand={len(cand)}", file=sys.stderr)
        sys.exit(1)

    n = len(ref)
    dot = na = nb = 0.0
    max_abs = sum_abs = sum_sq = 0.0
    for a, b in zip(ref, cand):
        d = abs(a - b)
        if d > max_abs:
            max_abs = d
        sum_abs += d
        sum_sq += d * d
        dot += a * b
        na += a * a
        nb += b * b

    cos = dot / (math.sqrt(na) * math.sqrt(nb)) if (na > 0 and nb > 0) else 0.0
    rmse = math.sqrt(sum_sq / n)
    mae = sum_abs / n

    ref_top5 = topk_indices(ref, min(5, n))
    cand_top5 = topk_indices(cand, min(5, n))
    top1_match = (ref_top5[0] == cand_top5[0])
    top5_overlap = len(set(ref_top5) & set(cand_top5))

    cand_sha = hashlib.sha256(struct.pack(f"<{n}f", *cand)).hexdigest()
    passed = (cos >= args.min_cosine) and (max_abs <= args.max_diff) and (top1_match or not args.require_top1)

    report = {
        "status": "PASS" if passed else "FAIL",
        "elements": n,
        "cosine_similarity": cos,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mae,
        "rmse": rmse,
        "ref_top5": ref_top5,
        "cand_top5": cand_top5,
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
        "cand_sha256": cand_sha,
        "ref_file": args.ref,
        "cand_file": args.cand,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
