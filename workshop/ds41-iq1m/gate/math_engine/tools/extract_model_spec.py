#!/usr/bin/env python3
"""Deterministically extract an immutable model spec JSON from a VegaJet pack.json.

Usage:
  python3 extract_model_spec.py \
      --pack-json $MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq/pack.json \
      --out /srv/dev-bulk/vj-ds41-swarm/math_engine/specs/models/ds41_giga_fitq_tp3.json \
      --name ds41_giga_fitq_tp3 \
      --tp 3 \
      --ctx 1048576
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def expected_unique_experts(k_kept: float, top_k: int, m_tokens: int) -> float:
    """Expected number of unique routed experts activated by M tokens (uniform approx)."""
    if k_kept <= 0 or m_tokens <= 0 or top_k <= 0:
        return 0.0
    p_not = max(0.0, 1.0 - float(top_k) / float(k_kept))
    return float(k_kept) * (1.0 - (p_not ** m_tokens))


def is_vision_or_aligner(pattern: str) -> bool:
    return pattern.startswith(("vision.", "aligner.", "image_"))


def tp_shard_factor(pattern: str, role: str, tp: int) -> int:
    """Return how many GPUs shard this tensor under TP=tp (1 = replicated, tp = sharded)."""
    if tp <= 1:
        return 1
    if role in ("routed-expert", "shared-expert"):
        return tp
    if role == "norm":
        return 1
    # Backbone attention/head projections that are TP-sharded across ranks.
    sharded_substrings = (
        ".attn.wq_b.weight",
        ".attn.wo_a.weight",
        ".attn.wo_b.weight",
        "head.weight",
    )
    if any(s in pattern for s in sharded_substrings):
        return tp
    return 1


def extract_spec(pack_path: Path, name: str, tp: int, ctx: int) -> dict:
    raw_bytes = pack_path.read_bytes()
    pack_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    pack = json.loads(raw_bytes.decode("utf-8"))

    model = pack["model"]
    struct = pack["structure"]
    prune = pack.get("prune", {})
    patterns = pack["patterns"]

    n_layer = int(model["n_layer"])
    n_expert_src = int(model["n_expert"])
    top_k = int(model["n_expert_used"])
    d_model = int(model["n_embd"])

    prune_layers = prune.get("layers", [])
    kept_per_layer = [len(ids) for _, ids in prune_layers]
    if len(kept_per_layer) != n_layer:
        # Preserve what is present without inventing entries.
        pass
    kept_total = sum(kept_per_layer)
    kept_mean = (kept_total / len(kept_per_layer)) if kept_per_layer else float(n_expert_src)
    kept_min = min(kept_per_layer) if kept_per_layer else n_expert_src
    kept_max = max(kept_per_layer) if kept_per_layer else n_expert_src

    by_role = defaultdict(lambda: {"tensors": 0, "bytes": 0})
    by_format = defaultdict(lambda: {"tensors": 0, "bytes": 0})
    backbone_by_role = defaultdict(lambda: {"tensors": 0, "bytes": 0})
    drafter_by_role = defaultdict(lambda: {"tensors": 0, "bytes": 0})
    vision_bytes = 0
    vision_tensors = 0

    total_tensors = 0
    total_bytes = 0

    # Active bytes tracking for backbone (excluding vision/aligner/drafter/embed).
    backbone_dense_all_bytes = 0
    backbone_dense_sharded_bytes = 0
    backbone_dense_replicated_bytes = 0
    backbone_shared_bytes = 0
    backbone_router_bytes = 0
    backbone_norm_bytes = 0
    backbone_routed_bytes = 0
    backbone_routed_matrices = 0
    head_bytes = 0
    embed_bytes = 0
    engram_wkv_bytes = 0
    drafter_total_bytes = 0
    drafter_total_tensors = 0

    extracted_patterns = []
    for p in patterns:
        cnt = int(p["count"])
        b_each = int(p["bytes_each"])
        b_tot = cnt * b_each
        role = p["role"]
        fmt = p["format"]
        pat = p["pattern"]
        drafter = bool(p.get("drafter", False))
        vision = is_vision_or_aligner(pat)

        total_tensors += cnt
        total_bytes += b_tot

        by_role[role]["tensors"] += cnt
        by_role[role]["bytes"] += b_tot
        by_format[fmt]["tensors"] += cnt
        by_format[fmt]["bytes"] += b_tot

        if drafter:
            drafter_by_role[role]["tensors"] += cnt
            drafter_by_role[role]["bytes"] += b_tot
            drafter_total_tensors += cnt
            drafter_total_bytes += b_tot
        elif vision:
            vision_tensors += cnt
            vision_bytes += b_tot
        else:
            backbone_by_role[role]["tensors"] += cnt
            backbone_by_role[role]["bytes"] += b_tot

            shard = tp_shard_factor(pat, role, tp)
            if pat == "embed.weight":
                embed_bytes += b_tot
            elif pat == "head.weight":
                head_bytes += b_tot
            elif role == "routed-expert":
                backbone_routed_bytes += b_tot
                backbone_routed_matrices += cnt
            elif role == "shared-expert":
                backbone_shared_bytes += b_tot
            elif role == "router":
                backbone_router_bytes += b_tot
            elif role == "norm":
                backbone_norm_bytes += b_tot
            elif role == "dense":
                if "engram.wkv.weight" in pat:
                    engram_wkv_bytes += b_tot
                backbone_dense_all_bytes += b_tot
                if shard > 1:
                    backbone_dense_sharded_bytes += b_tot
                else:
                    backbone_dense_replicated_bytes += b_tot

        extracted_patterns.append({
            "pattern": pat,
            "role": role,
            "src_dtype": p.get("src_dtype", ""),
            "format": fmt,
            "group": int(p.get("group", 0)),
            "rows": int(p.get("rows", 0)),
            "cols": int(p.get("cols", 0)),
            "count": cnt,
            "bytes_each": b_each,
            "bytes_total": b_tot,
            "drafter": drafter,
            "vision": vision,
            "rotated": bool(p.get("rotated", False)),
            "tp_shard": tp_shard_factor(pat, role, tp),
        })

    # Per-expert average bytes (3 matrices: gate, up, down) from actual pack.json tensors.
    bytes_per_routed_expert_full = (
        backbone_routed_bytes / kept_total if kept_total > 0 else 0.0
    )
    bytes_per_routed_expert_per_gpu = bytes_per_routed_expert_full / tp

    # Non-routed active weights read once per step (per GPU under TP).
    dense_per_gpu_step = (
        backbone_dense_replicated_bytes
        + backbone_dense_sharded_bytes / tp
        + backbone_shared_bytes / tp
        + backbone_router_bytes
        + backbone_norm_bytes
        + head_bytes / tp
    )

    # TP3 sharding summary for the entire pack vs active backbone.
    sharded_total_bytes = sum(
        p["bytes_total"] for p in extracted_patterns if p["tp_shard"] > 1
    )
    replicated_total_bytes = total_bytes - sharded_total_bytes
    per_gpu_total_bytes = replicated_total_bytes + sharded_total_bytes / tp

    backbone_total_bytes = (
        backbone_dense_all_bytes
        + backbone_shared_bytes
        + backbone_router_bytes
        + backbone_norm_bytes
        + backbone_routed_bytes
        + head_bytes
        + embed_bytes
    )
    backbone_replicated_bytes = (
        backbone_dense_replicated_bytes
        + backbone_router_bytes
        + backbone_norm_bytes
        + embed_bytes
    )
    backbone_sharded_bytes = backbone_total_bytes - backbone_replicated_bytes
    backbone_per_gpu_bytes = backbone_replicated_bytes + backbone_sharded_bytes / tp

    # Active bytes for M=1, M=12, Prefill M=128 using exact per-layer kept counts.
    active_bytes_m = {}
    for label, m_tok in [("M1", 1), ("M12", 12), ("Prefill_M128", 128)]:
        exp_unique_sum = sum(
            expected_unique_experts(k_l, top_k, m_tok) for k_l in kept_per_layer
        )
        routed_full_bytes = exp_unique_sum * bytes_per_routed_expert_full
        routed_gpu_bytes = routed_full_bytes / tp
        step_gpu_bytes = dense_per_gpu_step + routed_gpu_bytes
        active_bytes_m[label] = {
            "m_tokens": m_tok,
            "expected_unique_experts_total_40l": round(exp_unique_sum, 3),
            "expected_unique_experts_per_layer_avg": round(
                exp_unique_sum / len(kept_per_layer), 3
            ) if kept_per_layer else 0.0,
            "dense_per_gpu_bytes": int(round(dense_per_gpu_step)),
            "routed_active_full_bytes": int(round(routed_full_bytes)),
            "routed_active_per_gpu_bytes": int(round(routed_gpu_bytes)),
            "total_active_per_gpu_bytes": int(round(step_gpu_bytes)),
            "total_active_per_gpu_gib": round(step_gpu_bytes / (1024 ** 3), 4),
            "total_active_per_gpu_gb": round(step_gpu_bytes / 1e9, 4),
            "bytes_per_token_per_gpu": int(round(step_gpu_bytes / m_tok)),
        }

    # Exact pack.json data byte reconciliation.
    pack_data_bytes = int(pack["data"]["bytes"])
    diff_bytes = total_bytes - pack_data_bytes

    spec = {
        "schema_version": 1,
        "spec_type": "model",
        "spec_id": name,
        "source_pack": {
            "path": str(pack_path),
            "sha256": pack_sha256,
            "format": pack.get("format"),
            "version": pack.get("version"),
            "arch": pack.get("arch"),
            "source_dir": pack.get("source", {}).get("dir"),
            "source_shards": pack.get("source", {}).get("shards"),
            "source_bytes": pack.get("source", {}).get("bytes"),
            "data_bytes": pack_data_bytes,
            "pattern_sum_bytes": total_bytes,
            "byte_reconciliation_diff": diff_bytes,
            "data_shards": pack.get("data", {}).get("shards", []),
        },
        "serving_config": {
            "tp": tp,
            "ctx": ctx,
            "n_ctx_train": int(model["n_ctx_train"]),
        },
        "architecture": {
            "n_layer": n_layer,
            "d_model": d_model,
            "n_head": int(model["n_head"]),
            "n_head_kv": int(model["n_head_kv"]),
            "head_dim": int(model["head_dim"]),
            "q_lora": int(struct.get("q_lora", 0)),
            "qk_nope": int(struct.get("qk_nope", 0)),
            "qk_rope": int(struct.get("qk_rope", 0)),
            "v_head_dim": int(struct.get("v_head_dim", 0)),
            "o_groups": int(struct.get("o_groups", 0)),
            "index_topk": int(struct.get("index_topk", 0)),
            "index_head_dim": int(struct.get("index_head_dim", 0)),
            "n_index_heads": int(struct.get("n_index_heads", 0)),
            "hc_streams": int(struct.get("hc_streams", 0)),
            "hc_iters": int(struct.get("hc_iters", 0)),
            "n_expert_src": n_expert_src,
            "n_expert_used": top_k,
            "kv_elems_per_token": int(model.get("kv_elems_per_token", 0)),
            "n_kv_layers": int(model.get("n_kv_layers", 0)),
            "n_compressed_kv_layers": int(model.get("n_compressed_kv_layers", 0)),
        },
        "quantization": {
            "block_quant": pack.get("block_quant", {}),
            "expert_quant": pack.get("expert_quant", {}),
            "rotation": pack.get("rotation", {}),
            "formats_summary": pack.get("formats", []),
        },
        "prune_summary": {
            "src_experts": int(prune.get("src_experts", n_expert_src)),
            "kept_experts_max_cfg": int(prune.get("kept_experts", kept_max)),
            "layers_present": len(kept_per_layer),
            "kept_total_experts": kept_total,
            "kept_min_per_layer": kept_min,
            "kept_max_per_layer": kept_max,
            "kept_mean_per_layer": round(kept_mean, 3),
            "kept_experts_per_layer": kept_per_layer,
            "avg_bytes_per_routed_expert_full": int(round(bytes_per_routed_expert_full)),
            "avg_bytes_per_routed_expert_per_gpu": int(round(bytes_per_routed_expert_per_gpu)),
        },
        "totals": {
            "total_tensors": total_tensors,
            "total_bytes": total_bytes,
            "total_gb": round(total_bytes / 1e9, 4),
            "total_gib": round(total_bytes / (1024 ** 3), 4),
            "backbone_bytes": backbone_total_bytes,
            "backbone_gib": round(backbone_total_bytes / (1024 ** 3), 4),
            "drafter_tensors": drafter_total_tensors,
            "drafter_bytes": drafter_total_bytes,
            "drafter_gib": round(drafter_total_bytes / (1024 ** 3), 4),
            "vision_aligner_tensors": vision_tensors,
            "vision_aligner_bytes": vision_bytes,
            "vision_aligner_gib": round(vision_bytes / (1024 ** 3), 4),
            "by_role": dict(sorted(by_role.items())),
            "by_format": dict(sorted(by_format.items())),
            "backbone_by_role": dict(sorted(backbone_by_role.items())),
            "drafter_by_role": dict(sorted(drafter_by_role.items())),
        },
        "tp_sharding_summary": {
            "tp": tp,
            "pack_sharded_bytes": sharded_total_bytes,
            "pack_replicated_bytes": replicated_total_bytes,
            "pack_per_gpu_bytes": int(round(per_gpu_total_bytes)),
            "pack_per_gpu_gib": round(per_gpu_total_bytes / (1024 ** 3), 4),
            "backbone_sharded_bytes": backbone_sharded_bytes,
            "backbone_replicated_bytes": backbone_replicated_bytes,
            "backbone_per_gpu_bytes": int(round(backbone_per_gpu_bytes)),
            "backbone_per_gpu_gib": round(backbone_per_gpu_bytes / (1024 ** 3), 4),
            "backbone_dense_sharded_bytes": backbone_dense_sharded_bytes,
            "backbone_dense_replicated_bytes": backbone_dense_replicated_bytes,
            "backbone_shared_bytes": backbone_shared_bytes,
            "backbone_router_bytes": backbone_router_bytes,
            "backbone_routed_bytes": backbone_routed_bytes,
            "head_bytes": head_bytes,
            "embed_bytes": embed_bytes,
            "engram_wkv_bytes": engram_wkv_bytes,
        },
        "active_bytes_per_step": active_bytes_m,
        "external_tables": pack.get("external", []),
        "patterns": extracted_patterns,
    }
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract model spec JSON from pack.json")
    parser.add_argument("--pack-json", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tp", type=int, default=3)
    parser.add_argument("--ctx", type=int, default=1048576)
    args = parser.parse_args()

    spec = extract_spec(args.pack_json, args.name, args.tp, args.ctx)
    if spec["source_pack"]["byte_reconciliation_diff"] != 0:
        raise SystemExit(
            f"ERROR: pattern byte sum diff != 0 ({spec['source_pack']['byte_reconciliation_diff']})"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    print(
        f"  tensors={spec['totals']['total_tensors']} "
        f"bytes={spec['totals']['total_bytes']} ({spec['totals']['total_gib']:.2f} GiB) "
        f"diff=0"
    )
    print(
        f"  kept_experts: total={spec['prune_summary']['kept_total_experts']} "
        f"min={spec['prune_summary']['kept_min_per_layer']} "
        f"max={spec['prune_summary']['kept_max_per_layer']} "
        f"mean={spec['prune_summary']['kept_mean_per_layer']:.2f}"
    )
    print(
        f"  TP{args.tp} backbone per-GPU={spec['tp_sharding_summary']['backbone_per_gpu_gib']:.2f} GiB | "
        f"M1={spec['active_bytes_per_step']['M1']['total_active_per_gpu_gb']:.3f} GB/GPU | "
        f"M12={spec['active_bytes_per_step']['M12']['total_active_per_gpu_gb']:.3f} GB/GPU | "
        f"M128={spec['active_bytes_per_step']['Prefill_M128']['total_active_per_gpu_gb']:.3f} GB/GPU"
    )


if __name__ == "__main__":
    main()
