#!/usr/bin/env python3
"""Model-agnostic <5s CPU pre-flight audit for 1-2 day new-model attach on 3x MI50 (gfx906).

Emits:
  1. Active-byte physics floor vs symmetric 3x MI50 HBM2 (841 GB/s peak, 715 GB/s sustained/card = 2.52 TB/s total)
  2. Red flags: replicated heavy weights, uneven TP=3 head splits, BF16/FP8 heavy matrices
  3. Auto-extracted `xray_shapes.json` (unique active GEMV/MoE shapes sorted by bytes) for zero-LLM autotuning
  4. Deterministic cache key `plan_<model_hash>.json`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PEAK_BW_CARD_GBS = 841.0
SUST_BW_CARD_GBS = 715.0  # 85% calibrated sustained HBM2/card
CONSERV_BW_CARD_GBS = 631.0  # 75% conservative HBM2/card


def audit_pack(pack_dir: Path, tp: int = 3, out_dir: Path | None = None) -> Dict[str, Any]:
    pj_path = pack_dir / "pack.json"
    if not pj_path.exists():
        raise SystemExit(f"attach_preflight: missing {pj_path}")
    raw = pj_path.read_bytes()
    model_hash = hashlib.sha256(raw).hexdigest()[:12]
    p = json.loads(raw.decode("utf-8"))

    model = p.get("model") or {}
    prune = p.get("prune") or {}
    n_layer = int(model.get("n_layer") or 0)
    n_head = int(model.get("n_head") or 0)
    n_head_kv = int(model.get("n_head_kv") or 0)
    kept_exp = int(prune.get("kept_experts") or model.get("n_expert") or 1)
    used_exp = int(model.get("n_expert_used") or 1)

    flags: List[str] = []
    if tp > 1 and n_head > 0 and (n_head % tp) != 0:
        flags.append(f"UNEVEN_TP_HEADS: n_head={n_head} not divisible by TP={tp} (put smaller split on PCIe-x8 Card 45)")
    if tp > 1 and n_head_kv > 1 and (n_head_kv % tp) != 0:
        flags.append(f"UNEVEN_TP_KV_HEADS: n_head_kv={n_head_kv} not divisible by TP={tp}")

    total_sharded_b = 0.0
    total_replicated_b = 0.0
    shapes: List[Dict[str, Any]] = []

    for pat in p.get("patterns") or []:
        name = str(pat.get("pattern") or "")
        if pat.get("drafter") or any(name.startswith(x) for x in ("aligner.", "vision.", "image_", "embed.")):
            continue
        fmt = str(pat.get("format") or "")
        cnt = int(pat.get("count") or 0)
        be = int(pat.get("bytes_each") or 0)
        rows = int(pat.get("rows") or 0)
        cols = int(pat.get("cols") or 0)
        tot = float(cnt * be)
        is_routed = ".experts." in name
        active_b = tot * used_exp / max(1, kept_exp) if is_routed else tot

        # Conservative heuristic: norms, routers, HC, indexer, wq_a, wkv, engram.wkv are typically replicated
        replicated = any(k in name for k in ("norm", "hc_", "gate.weight", "indexer", "compressor", "wq_a", "wkv", "sink", "bias"))
        if replicated:
            total_replicated_b += active_b
            if active_b >= 200e6:
                flags.append(f"HEAVY_REPLICATED: {name} ({fmt}, {active_b/1e6:.1f} MB replicated on every rank)")
        else:
            total_sharded_b += active_b

        if fmt == "verbatim" and active_b >= 200e6:
            flags.append(f"HEAVY_VERBATIM_FP8_BF16: {name} ({active_b/1e6:.1f} MB verbatim -> W4 candidate)")

        if rows > 1 and cols > 1 and active_b >= 1e6:
            shapes.append({
                "pattern": name,
                "format": fmt,
                "rows": rows,
                "cols": cols,
                "count": cnt,
                "active_mb": round(active_b / 1e6, 2),
                "sharded_tp": not replicated,
                "per_card_mb": round((active_b if replicated else active_b / max(1, tp)) / 1e6, 2),
            })

    shapes.sort(key=lambda s: -s["per_card_mb"])
    per_card_gb = (total_sharded_b / max(1, tp) + total_replicated_b) / 1e9
    total_active_gb = (total_sharded_b + total_replicated_b) / 1e9

    bar0_ms_est = (2 * n_layer * 10.0) / 1000.0  # 2 ARs/layer * ~10 us
    host_kv_ms_est = 0.50
    floor_85_ms = (per_card_gb / SUST_BW_CARD_GBS) * 1000.0 + bar0_ms_est + host_kv_ms_est
    floor_75_ms = (per_card_gb / CONSERV_BW_CARD_GBS) * 1000.0 + bar0_ms_est + host_kv_ms_est

    report = {
        "model_hash": model_hash,
        "pack_dir": str(pack_dir),
        "arch": p.get("arch", "unknown"),
        "tp": tp,
        "n_layer": n_layer,
        "n_head": n_head,
        "kept_experts": kept_exp,
        "used_experts": used_exp,
        "hw_assumptions": {
            "peak_bw_per_card_gbs": PEAK_BW_CARD_GBS,
            "sust_85_bw_per_card_gbs": SUST_BW_CARD_GBS,
            "conserv_75_bw_per_card_gbs": CONSERV_BW_CARD_GBS,
            "symmetric_hbm2_split": True,
            "asymmetric_pcie_card": "Card 45 (Gen3 x8)",
        },
        "active_bytes": {
            "total_active_gb": round(total_active_gb, 3),
            "sharded_total_gb": round(total_sharded_b / 1e9, 3),
            "replicated_per_card_gb": round(total_replicated_b / 1e9, 3),
            "per_card_active_gb": round(per_card_gb, 3),
        },
        "physics_floor_m1": {
            "hbm_85_ms": round((per_card_gb / SUST_BW_CARD_GBS) * 1000.0, 2),
            "bar0_est_ms": round(bar0_ms_est, 2),
            "host_kv_est_ms": host_kv_ms_est,
            "total_floor_85_ms": round(floor_85_ms, 2),
            "ceiling_85_tok_s": round(1000.0 / floor_85_ms, 1),
            "total_floor_75_ms": round(floor_75_ms, 2),
            "ceiling_75_tok_s": round(1000.0 / floor_75_ms, 1),
        },
        "flags": flags,
        "top_shapes_count": len(shapes),
        "attach_pipeline": [
            f"1. Pre-flight complete: plan_{model_hash}.json + xray_shapes.json",
            "2. Build 2-layer exact-geometry synthetic twin: fast_lab/build_twin2_pack.py",
            "3. Zero-LLM deterministic calibration tournament: fast_lab/autotune_hsaco.py on xray_shapes.json",
            "4. Surgical LLM clean-slate pass ONLY on remaining >=3x floor novel ops",
        ],
    }

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"plan_{model_hash}.json").write_text(json.dumps(report, indent=2) + "\n")
        (out_dir / "xray_shapes.json").write_text(json.dumps(shapes, indent=2) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Model-agnostic <5s CPU pre-flight audit for 3x MI50 attach")
    ap.add_argument("pack_dir", type=Path, help="Pack directory containing pack.json")
    ap.add_argument("--tp", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory to write plan_<hash>.json + xray_shapes.json")
    args = ap.parse_args()
    rep = audit_pack(args.pack_dir, tp=args.tp, out_dir=args.out_dir)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
