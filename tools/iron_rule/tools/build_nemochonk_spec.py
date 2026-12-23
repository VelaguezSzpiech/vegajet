#!/usr/bin/env python3
"""Rebuild math_engine/specs/{models,plans}/nemochonk_nano_tp3.json from inputs/gguf_tensors.tsv.

All weight bytes and dtypes are derived strictly from the real GGUF tensor table
(sh0wie Q8_0-MXFP4-MTP header: ggml types 0=F32, 8=Q8_0, 39=MXFP4), not from
safetensors assumptions. Experts stay native MXFP4 (17 B / 32 elements, UE8M0).
"""
import collections
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
SPECS = ROOT / "math_engine" / "specs"
NAME = "nemochonk_nano_tp3"
TP = 3

TYPE_MAP = {0: ("F32", "F32"), 8: ("Q8_0", "Q8_0"), 39: ("MXFP4", "MXFP4")}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs():
    tsv_path = INPUTS / "gguf_tensors.tsv"
    meta_path = INPUTS / "gguf_metadata.json"
    params_path = INPUTS / "params.json"
    rows = list(csv.DictReader(tsv_path.open("r", encoding="utf-8"), delimiter="\t"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    params = json.loads(params_path.read_text(encoding="utf-8"))
    return rows, meta, params, {
        "gguf_tensors_tsv_sha256": sha256_file(tsv_path),
        "gguf_metadata_json_sha256": sha256_file(meta_path),
        "params_json_sha256": sha256_file(params_path),
    }


def main():
    rows, meta, params, hashes = load_inputs()

    by_blk = collections.defaultdict(list)
    for r in rows:
        name = r["name"]
        bidx = int(name.split(".")[1]) if name.startswith("blk.") else -1
        suf = name.split(".", 2)[2] if bidx >= 0 else name
        tid = int(r["ggml_type_id"])
        dims = [int(x) for x in r["dims"].split("x")]
        nbytes = int(r["bytes"])
        by_blk[bidx].append((name, suf, tid, dims, nbytes))

    gdp_blks = sorted(b for b, ts in by_blk.items() if 0 <= b < 40 and any(x[1] == "ssm_a.weight" for x in ts))
    sattn_blks = sorted(b for b, ts in by_blk.items() if 0 <= b < 40 and any(x[1] == "indexer.attn_k.weight" for x in ts))
    moe_blks = sorted(b for b, ts in by_blk.items() if 0 <= b < 40 and any(x[1] == "ffn_up_exps.weight" for x in ts))
    dense_ffn_blks = sorted(b for b, ts in by_blk.items() if 0 <= b < 40 and any(x[1] == "ffn_up.weight" for x in ts))
    gdp_set, sattn_set = set(gdp_blks), set(sattn_blks)

    def classify(bidx, suf, tid, dims):
        """Return (role, component, tp_shard, rank_fracs_even, is_drafter)."""
        drafter = (bidx == 40)
        if bidx == -1:
            if suf == "token_embd.weight":
                return "dense", "embed", 1, (1.0, 1.0, 1.0), False
            if suf == "output.weight":
                return "dense", "lm-head", TP, (87392 / 262144, 87392 / 262144, 87360 / 262144), False
            return "norm", "norm-hc", 1, (1.0, 1.0, 1.0), False

        if suf in ("ffn_up_exps.weight", "ffn_down_exps.weight"):
            return "routed-expert", "routed-expert", TP, (1376 / 4096, 1376 / 4096, 1344 / 4096), drafter
        if suf in ("ffn_up_shexp.weight", "ffn_down_shexp.weight"):
            return "shared-expert", "shared-expert", TP, (1376 / 4096, 1376 / 4096, 1344 / 4096), drafter
        if suf in ("ffn_up.weight", "ffn_down.weight"):
            return "dense", "dense-ffn", TP, (1 / 3, 1 / 3, 1 / 3), drafter
        if suf == "ffn_gate_inp.weight":
            return "router", "router", 1, (1.0, 1.0, 1.0), drafter
        if suf == "exp_probs_b.bias":
            return "norm", "router-bias", 1, (1.0, 1.0, 1.0), drafter
        if suf in ("ffn_latent_down.weight", "ffn_latent_up.weight"):
            return "dense", "latent-proj", 1, (1.0, 1.0, 1.0), drafter
        if suf.startswith("nextn."):
            if "eh_proj" in suf:
                return "dense", "mtp-eh-proj", 1, (1.0, 1.0, 1.0), True
            return "norm", "mtp-norm", 1, (1.0, 1.0, 1.0), True
        if suf.startswith("indexer."):
            if tid == 8 or suf == "indexer.proj.weight":
                return "dense", "indexer", 1, (1.0, 1.0, 1.0), drafter
            return "norm", "indexer-norm", 1, (1.0, 1.0, 1.0), drafter
        if suf.startswith("hc_") or suf in ("attn_norm.weight", "ffn_norm.weight", "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight"):
            return "norm", "norm-hc", 1, (1.0, 1.0, 1.0), drafter
        if bidx in gdp_set:
            if suf in ("ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight"):
                return "norm", "gdp-scalar", TP, (1 / 3, 1 / 3, 1 / 3), False
            return "dense", "gdp", TP, (1 / 3, 1 / 3, 1 / 3), False
        # Sparse attention (blk in sattn_set or blk 40)
        if suf in ("attn_q.weight", "attn_output.weight"):
            # 16 Q heads -> 6 / 5 / 5 across TP=3
            return "dense", "sparse-attn-qo", TP, (6 / 16, 5 / 16, 5 / 16), drafter
        if suf in ("attn_k.weight", "attn_v.weight"):
            return "dense", "sparse-attn-kv", 1, (1.0, 1.0, 1.0), drafter
        raise ValueError(f"Unclassified tensor: blk={bidx} suf={suf} tid={tid} dims={dims}")

    pat_agg = collections.OrderedDict()
    by_role = collections.defaultdict(lambda: {"bytes": 0, "tensors": 0})
    backbone_by_role = collections.defaultdict(lambda: {"bytes": 0, "tensors": 0})
    drafter_by_role = collections.defaultdict(lambda: {"bytes": 0, "tensors": 0})
    by_component = collections.defaultdict(lambda: {"bytes": 0, "tensors": 0, "params": 0})

    pack_sharded = pack_replicated = 0
    bb_sharded = bb_replicated = 0
    rank_used = [0, 0, 0]
    bb_rank_used = [0, 0, 0]

    # Track exact active M=1 trunk dense bytes per rank (excl token_embd and MTP blk.40)
    dense_active_rank = [0.0, 0.0, 0.0]
    dense_active_full = 0

    for bidx in sorted(by_blk):
        for name, suf, tid, dims, nbytes in sorted(by_blk[bidx], key=lambda x: x[0]):
            role, comp, tp_shard, rfracs, drafter = classify(bidx, suf, tid, dims)
            src_dtype, fmt = TYPE_MAP[tid]
            el = math.prod(dims)
            if len(dims) == 1:
                r_dim, c_dim = dims[0], 1
            elif len(dims) == 2:
                # GGUF dims are [ne0, ne1] = [in_cols, out_rows]
                c_dim, r_dim = dims[0], dims[1]
            else:
                # 3D expert bank: [in_cols, out_rows, n_experts] -> rows = out_rows*n_experts, cols = in_cols
                c_dim, r_dim = dims[0], dims[1] * dims[2]

            pat_name = re.sub(r"^blk\.\d+\.", "blk.N.", name)
            if drafter:
                pat_name = "mtp." + suf
            elif bidx in sattn_set and suf in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"):
                pat_name = f"blk.SATTN.{suf}"
            elif bidx in gdp_set and suf in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"):
                pat_name = f"blk.GDP.{suf}"

            key = (pat_name, src_dtype, fmt, tuple(dims), r_dim, c_dim, role, comp, tp_shard, drafter)
            rec = pat_agg.setdefault(key, [0, 0])
            rec[0] += 1
            rec[1] += nbytes

            by_role[role]["bytes"] += nbytes
            by_role[role]["tensors"] += 1
            by_component[comp]["bytes"] += nbytes
            by_component[comp]["tensors"] += 1
            by_component[comp]["params"] += el
            if drafter:
                drafter_by_role[role]["bytes"] += nbytes
                drafter_by_role[role]["tensors"] += 1
            else:
                backbone_by_role[role]["bytes"] += nbytes
                backbone_by_role[role]["tensors"] += 1

            if tp_shard == TP:
                pack_sharded += nbytes
                if not drafter:
                    bb_sharded += nbytes
            else:
                pack_replicated += nbytes
                if not drafter:
                    bb_replicated += nbytes

            for rk in range(TP):
                rk_b = int(round(nbytes * rfracs[rk]))
                rank_used[rk] += rk_b
                if not drafter:
                    bb_rank_used[rk] += rk_b

            if not drafter and name != "token_embd.weight" and role != "routed-expert":
                dense_active_full += nbytes
                for rk in range(TP):
                    dense_active_rank[rk] += nbytes * rfracs[rk]

    m_cfg, g_cfg, d_cfg = params["moe"], params["gdp"], params["dsa"]
    n_exp = m_cfg["num_experts"]
    top_k = m_cfg["num_experts_per_tok"]
    n_moe = len(moe_blks)
    # Exact per-expert bytes from GGUF TSV: 2 * 855,638,016 / 512 = 3,342,336 B (native MXFP4 17 B / 32)
    expert_bytes_full = (855638016 * 2) // n_exp
    assert expert_bytes_full == 3342336
    crit_dense_bytes = int(round(max(dense_active_rank)))
    crit_expert_frac = 1376 / 4096  # 32-aligned even TP=3 split: 1376 / 1376 / 1344

    def active_step(M):
        uniq_per_layer = n_exp * (1.0 - (1.0 - top_k / n_exp) ** M)
        uniq_total = n_moe * uniq_per_layer
        routed_full = int(round(uniq_total * expert_bytes_full))
        routed_crit = int(round(routed_full * crit_expert_frac))
        total_crit = routed_crit + crit_dense_bytes
        return {
            "m_tokens": M,
            "expected_unique_experts_per_layer_avg": round(uniq_per_layer, 3),
            "expected_unique_experts_total_28l": round(uniq_total, 3),
            "expected_unique_experts_total_40l": round(uniq_total, 3),  # compat alias for offload_model.py
            "routed_active_full_bytes": routed_full,
            "routed_active_per_gpu_bytes": routed_crit,
            "dense_per_gpu_bytes": crit_dense_bytes,
            "dense_active_full_bytes": dense_active_full,
            "total_active_per_gpu_bytes": total_crit,
            "bytes_per_token_per_gpu": total_crit // M,
            "total_active_per_gpu_gb": round(total_crit / 1e9, 4),
            "total_active_per_gpu_gib": round(total_crit / 2**30, 4),
        }

    patterns = []
    for k, v in pat_agg.items():
        pat_name, src_dtype, fmt, dims, r_dim, c_dim, role, comp, tp_shard, drafter = k
        patterns.append({
            "pattern": pat_name,
            "src_dtype": src_dtype,
            "format": fmt,
            "shape": list(dims),
            "rows": r_dim,
            "cols": c_dim,
            "role": role,
            "component": comp,
            "tp_shard": tp_shard,
            "drafter": drafter,
            "vision": False,
            "count": v[0],
            "bytes_each": v[1] // v[0],
            "bytes_total": v[1],
        })

    total_bytes = sum(v["bytes"] for v in by_role.values())
    bb_bytes = sum(v["bytes"] for v in backbone_by_role.values())
    dr_bytes = sum(v["bytes"] for v in drafter_by_role.values())

    spec = {
        "schema_version": 1,
        "spec_type": "model",
        "spec_id": NAME,
        "source_pack": {
            "kind": "gguf-tensor-table",
            "model_name": meta.get("general.name", "Nano Official"),
            "quant_flavor": "sh0wie Q8_0-MXFP4-MTP GGUF (types: 0=F32, 8=Q8_0, 39=MXFP4)",
            "file_type": meta.get("general.file_type"),
            **hashes,
        },
        "serving_config": {
            "tp": TP,
            "ctx": 131072,
            "n_ctx_train": params["max_position_embeddings"],
            "sharding_layout": "even_32aligned_tp3",
        },
        "architecture": {
            "d_model": params["dim"],
            "n_layer": 40,
            "n_subblocks_pattern": params["n_layers"],
            "n_mixer_gdp": len(gdp_blks),
            "n_mixer_sparse_attn": len(sattn_blks),
            "n_moe_layers": n_moe,
            "n_dense_ffn": len(dense_ffn_blks),
            "n_mixer_only": 40 - n_moe - len(dense_ffn_blks),
            "n_mtp_layers": params["mtp"]["n_layers"],
            "mtp_depth": params["mtp"]["depth"],
            "vocab": params["vocab_size"],
            "n_head": params["n_heads"],
            "n_head_kv": params["n_kv_heads"],
            "head_dim": params["head_dim"],
            "index_heads": d_cfg["n_heads"],
            "index_head_dim": d_cfg["head_dim"],
            "index_topk": d_cfg["topk"],
            "gdp_heads": g_cfg["n_qk_heads"],
            "gdp_qk_dim": g_cfg["qk_head_dim"],
            "gdp_v_dim": g_cfg["v_head_dim"],
            "gdp_conv": g_cfg["conv_kernel_size"],
            "gdp_householder": g_cfg["num_householder"],
            "n_expert_src": n_exp,
            "n_expert_used": top_k,
            "n_shared_expert": m_cfg["num_shared_experts"],
            "latent_dim": m_cfg["expert_latent_dim"],
            "expert_hidden_dim": m_cfg["expert_hidden_dim"],
            "dense_hidden_dim": params["hidden_dim"],
            "residual_streams": params["residual"]["wide_residual"]["num_residuals"],
            "shortcut_moe_pos1": m_cfg["shortcut_moe_pos1"],
            "expert_latent_rms_norm": m_cfg["expert_latent_rms_norm"],
            "router_bias_space": m_cfg["router_bias_space"],
            "mtp_fp8_kv_cache": params["mtp"]["dsa"]["fp8_kv_cache"],
        },
        "quantization": {
            "trunk_projections": "Q8_0 (1.0625 B/param, 34 B / 32)",
            "routed_experts": "MXFP4 native (0.53125 B/param, 17 B / 32, E2M1 + UE8M0)",
            "router_gate": "F32 (4.0 B/param, verbatim in GGUF)",
            "norms_conv_scalars": "F32 (4.0 B/param, verbatim in GGUF)",
            "embeddings_and_head": "Q8_0 (1.0625 B/param)",
        },
        "patterns": patterns,
        "totals": {
            "total_bytes": total_bytes,
            "total_gb": round(total_bytes / 1e9, 4),
            "total_gib": round(total_bytes / 2**30, 4),
            "total_tensors": len(rows),
            "backbone_bytes": bb_bytes,
            "backbone_gib": round(bb_bytes / 2**30, 4),
            "drafter_bytes": dr_bytes,
            "drafter_gib": round(dr_bytes / 2**30, 4),
            "by_role": dict(sorted(by_role.items())),
            "backbone_by_role": dict(sorted(backbone_by_role.items())),
            "drafter_by_role": dict(sorted(drafter_by_role.items())),
            "by_component": dict(sorted(by_component.items())),
        },
        "tp_sharding_summary": {
            "tp": TP,
            "pack_sharded_bytes": pack_sharded,
            "pack_replicated_bytes": pack_replicated,
            "backbone_sharded_bytes": bb_sharded,
            "backbone_replicated_bytes": bb_replicated,
            "backbone_per_gpu_bytes": max(bb_rank_used),
            "backbone_per_gpu_gib": round(max(bb_rank_used) / 2**30, 4),
            "pack_per_gpu_bytes": max(rank_used),
            "pack_per_gpu_gib": round(max(rank_used) / 2**30, 4),
            "per_rank_weight_bytes_even": rank_used,
            "per_rank_backbone_bytes_even": bb_rank_used,
        },
        "active_bytes_per_step": {
            "M1": active_step(1),
            "M2": active_step(2),
            "M3": active_step(3),
            "M4": active_step(4),
            "Prefill_M64": active_step(64),
            "Prefill_M128": active_step(128),
            "Prefill_M256": active_step(256),
            "Prefill_M512": active_step(512),
        },
        "prune_summary": {
            "kept_experts_per_layer": [n_exp] * n_moe,
            "kept_mean_per_layer": float(n_exp),
            "avg_bytes_per_routed_expert_full": expert_bytes_full,
        },
        "external_tables": [],
    }

    # Facts measured on the checksum-verified GGUF itself (scan/facts.py, zscan.py, neurons.py)
    facts_path = INPUTS / "weight_facts.json"
    if facts_path.exists():
        spec["verified_weights"] = json.loads(facts_path.read_text(encoding="utf-8"))
        assert spec["verified_weights"]["tensor_table_bytes_padded"] == total_bytes
        spec["source_pack"]["weight_facts_json_sha256"] = sha256_file(facts_path)

    # Resident plan (weights-only placement from real GGUF tensor table; no measured engine arena yet)
    plan = {
        "schema_version": 1,
        "spec_type": "resident_plan",
        "spec_id": NAME,
        "hw_id": "3x_mi50_gfx906",
        "source": "build_nemochonk_spec.py (from inputs/gguf_tensors.tsv)",
        "source_sha256": hashes["gguf_tensors_tsv_sha256"],
        "scope": "DERIVED weights-only placement from sh0wie Q8_0-MXFP4-MTP GGUF tensor table (even 32-aligned TP=3); no measured NemoChonk engine arena yet.",
        "ranks": [
            {
                "rank": rk,
                "used": rank_used[rk],
                "cap": 32427003904,
                "rx_capacity": 0,
                "reserve": 134217728,
                "outside_bytes": 0,
            }
            for rk in range(TP)
        ],
    }

    (SPECS / "models" / f"{NAME}.json").write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (SPECS / "plans" / f"{NAME}.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
        "per_rank_weight_gib": [round(x / 2**30, 4) for x in rank_used],
        "headroom_vs_30_2gib": [round((32427003904 - x - 134217728) / 2**30, 4) for x in rank_used],
        "M1_crit_weights_gb": round(spec["active_bytes_per_step"]["M1"]["total_active_per_gpu_bytes"] / 1e9, 4),
        "M1_dense_crit_gb": round(crit_dense_bytes / 1e9, 4),
        "M1_routed_crit_gb": round(spec["active_bytes_per_step"]["M1"]["routed_active_per_gpu_bytes"] / 1e9, 4),
        "patterns": len(patterns),
    }, indent=2))


if __name__ == "__main__":
    main()
