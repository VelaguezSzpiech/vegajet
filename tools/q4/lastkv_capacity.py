#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline, *projected* per-rank cache bytes, not a server admission or speed test.

Defaults match the existing 3-rank live server's GDN provisioning, index scan &
head placement. For this projection the two attention owners additionally keep
both donor heads locally: the trained cross-head projections need both. No
offload, prefix reuse, prefix snapshots or optional middle-card head moves.
"""
import argparse
import json
from pathlib import Path

GIB = 1 << 30
CAP = 302 * GIB // 10
PACK = {"k8v4": 260 + 144, "k8v8-estimate": 260 * 2, "bf16-estimate": 256 * 4}
DEFAULT_PLAN = Path(__file__).resolve().parents[2] / "tools/iron_rule/specs/plans/qwen4_35b_a3b_udq4kxl_tp3.json"


def model(slots, context, rank, mode, fmt="k8v4", mtp=True, extra_window=2048):
    """Fixed preview config (C=2048, sink=1024, 9 consumers), rounded pool allocation.
    Only k8v4 matches actual q4_abi.hpp storage. Two other widths are hypothetical.
    The second sliding window is a conservative staging assumption, not measured.
    """
    if not (1 <= slots <= 30 and 1 <= context <= 1048576 and rank in (0, 1, 2)):
        raise ValueError("slots 1..30, context 1..1048576, rank 0..2")
    if mode not in ("stock", "lastkv") or fmt not in PACK or extra_window < 0:
        raise ValueError("unsupported plan")
    owns = int(rank != 1)
    qk = (5, 6, 5)[rank]
    vh, dim, verify = 2 * qk, 128, 8
    cd = (2 * qk + vh) * dim
    rings = 10 + int(mtp) * owns  # middle card participates in 10 trunk index scans only
    each = PACK[fmt]
    local = 1024 + 2048 + extra_window + verify  # physical ring, also allocated at short context
    return {
        "trunk_historical_kv": slots * context * each * owns * (2 if mode == "lastkv" else 10),
        "consumer_windows": slots * local * each * owns * (9 if mode == "lastkv" else 0),
        "pooled_indexes": slots * ((context + 3) // 4) * 132 * rings,
        "raw_index_rings": slots * 64 * 256 * rings,
        "mtp_kv": slots * context * each * owns * int(mtp),
        # q4_runtime.hpp::take_caches and q4_attn.hpp::GdnPolicy::bytes.
        # GDN_HALF is presence parsed during allocation, even when set to "0".
        "gdn_and_pending": slots * 30 * (
            (4 + 3 + verify) * cd * 4 + vh * dim * dim * 4
            + 2 * verify * (qk * dim + vh * dim + 2 * vh) * 4
            + vh * (3 * 260 * 4 + 32768)),
        "ple_history": slots * (9 + 9 + verify) * 8192 * 4,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--ctx", type=int, nargs="+", default=[250000, 500000])
    p.add_argument("--kv-format", choices=PACK, default="k8v4")
    p.add_argument("--no-mtp-cache", action="store_true", help="projection only: requires skipping cache allocation, not just turning drafting off")
    p.add_argument("--extra-window", type=int, default=2048, help="extra consumer window/staging rows per chat, beyond sink+window+verify")
    p.add_argument("--weights-plan", type=Path, default=DEFAULT_PLAN, help="weights-only TP3 plan, existing model by default, NOT measured LastKV weights")
    p.add_argument("--other-bytes", type=int, nargs=3, metavar=("R0","R1","R2"), help="per-rank extra allocations: adapters, scratch, kobjects, prefix reservations, staging, allocator slack; exclude model and modeled caches")
    args = p.parse_args()
    if args.other_bytes and min(args.other_bytes) < 0:
        p.error("--other-bytes must be nonnegative")
    try:
        table = json.loads(args.weights_plan.read_text())["ranks"]
        if len(table) != 3 or sorted(x["rank"] for x in table) != [0,1,2]:
            raise ValueError("weights plan must contain ranks 0,1,2")
        weights = [x["used"] for x in sorted(table, key=lambda x: x["rank"])]
        if any(type(w) is not int or w < 0 for w in weights):
            raise ValueError("invalid weight bytes")
        cases = []
        for context in args.ctx:
            for mode in ("stock", "lastkv"):
                ranks = []
                for rank in range(3):
                    parts = model(args.slots, context, rank, mode, args.kv_format, not args.no_mtp_cache, args.extra_window)
                    other = args.other_bytes[rank] if args.other_bytes is not None else 0
                    left = CAP - weights[rank] - sum(parts.values()) - other - (GIB // 2)
                    ranks.append({"rank": rank, "modeled_cache": parts, "model_weight_bytes_assumed": weights[rank],
                                  "other_bytes_supplied": other if args.other_bytes is not None else None,
                                  "guard_bytes": GIB // 2, "remaining_bytes": left})
                cases.append({"mode": mode, "context": context, "slots": args.slots, "ranks": ranks,
                              "arithmetic_verdict": "over_budget" if min(r["remaining_bytes"] for r in ranks) < 0 else
                              ("within_supplied_budget" if args.other_bytes is not None else "headroom_before_unmodeled_allocations")})
    except (OSError, KeyError, TypeError, ValueError) as e:
        p.error(str(e))
    print(json.dumps({"units": "bytes", "per_rank_cap": CAP, "kv_format": args.kv_format,
                      "weights_plan": args.weights_plan.name,
                      "scope": "TP3 projection only; not a runtime fit, performance result, or supported context. Base plan proxy, confirm all rank weights/residency. LastKV duplicates both donor heads on each of R0/R2; each holds one own head. R1 retains trunk indexes. Analytic projection assumes independently quantizable donor/windows, with no dense history workspace. Verify on device. No parked/prefix sharing or mutable host spill credited.",
                      "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
