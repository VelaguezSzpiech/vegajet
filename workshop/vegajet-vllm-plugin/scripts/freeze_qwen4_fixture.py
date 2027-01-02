#!/usr/bin/env python3
"""C2: Freeze Qwen4-35B-A3B GGUF metadata, TP=2 MoE geometry, and VRAM budget (CPU-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
}

GGML_BLOCK_INFO = {
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
}


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, t: int):
    if t == 0:
        return struct.unpack("<B", f.read(1))[0]
    if t == 1:
        return struct.unpack("<b", f.read(1))[0]
    if t == 2:
        return struct.unpack("<H", f.read(2))[0]
    if t == 3:
        return struct.unpack("<h", f.read(2))[0]
    if t == 4:
        return struct.unpack("<I", f.read(4))[0]
    if t == 5:
        return struct.unpack("<i", f.read(4))[0]
    if t == 6:
        return struct.unpack("<f", f.read(4))[0]
    if t == 7:
        return struct.unpack("<?", f.read(1))[0]
    if t == 8:
        return _read_str(f)
    if t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if cnt > 64:
            if et in (0, 1, 7):
                f.seek(cnt, 1)
            elif et in (2, 3):
                f.seek(cnt * 2, 1)
            elif et in (4, 5, 6):
                f.seek(cnt * 4, 1)
            elif et in (10, 11, 12):
                f.seek(cnt * 8, 1)
            elif et == 8:
                for _ in range(cnt):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
            return f"<array type={et} len={cnt}>"
        return [_read_val(f, et) for _ in range(cnt)]
    if t == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if t == 11:
        return struct.unpack("<q", f.read(8))[0]
    if t == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata type {t}")


def scan_model_dir(model_dir: Path, hash_header_bytes: int = 1024 * 1024) -> dict:
    shards = sorted(model_dir.glob("*.gguf"))
    if len(shards) != 2:
        raise SystemExit(f"Expected 2 GGUF shards in {model_dir}, found {len(shards)}")

    meta: dict = {}
    layer_moe: dict[int, dict] = {}
    shard_info = []
    total_size = 0

    for idx, shard in enumerate(shards):
        size = shard.stat().st_size
        total_size += size
        ok_marker = shard.with_name(shard.name + ".ok").exists()
        with open(shard, "rb") as f:
            head_hash = hashlib.sha256(f.read(hash_header_bytes)).hexdigest()
            f.seek(0)
            magic = f.read(4)
            if magic != b"GGUF":
                raise SystemExit(f"Invalid GGUF magic in {shard}: {magic!r}")
            ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                k = _read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                v = _read_val(f, vt)
                if idx == 0:
                    if k == "tokenizer.chat_template":
                        meta[k] = {
                            "length": len(v),
                            "sha256": hashlib.sha256(v.encode("utf-8")).hexdigest(),
                        }
                    elif not k.startswith("tokenizer.ggml.tokens") and not k.startswith("tokenizer.ggml.merges") and not k.startswith("tokenizer.ggml.scores") and not k.startswith("tokenizer.ggml.token_type"):
                        meta[k] = v
            for _ in range(n_tensors):
                name = _read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                ttype, _off = struct.unpack("<IQ", f.read(12))
                if name.startswith("blk.") and "exps" in name:
                    parts = name.split(".")
                    blk = int(parts[1])
                    suffix = ".".join(parts[2:])
                    layer_moe.setdefault(blk, {})[suffix] = {
                        "dims": dims,
                        "type_id": ttype,
                        "type_name": GGML_TYPES.get(ttype, str(ttype)),
                    }
        shard_info.append({
            "name": shard.name,
            "path": str(shard),
            "size_bytes": size,
            "ok_marker": ok_marker,
            "header_1mib_sha256": head_hash,
            "version": ver,
            "tensor_count": n_tensors,
            "kv_count": n_kv,
        })

    hidden_size = int(meta["qwen4exp.embedding_length"])
    num_layers = int(meta["qwen4exp.block_count"])
    num_experts = int(meta["qwen4exp.expert_count"])
    inter_full = int(meta["qwen4exp.expert_feed_forward_length"])
    top_k = int(meta["qwen4exp.expert_used_count"])
    tp_size = 2
    inter_local = inter_full // tp_size

    quant_mix = {
        "w13_q4k_w2_q5k_layers": [],
        "w13_q4k_w2_q6k_layers": [],
        "w13_q5k_w2_q5k_layers": [],
        "w13_q5k_w2_q6k_layers": [],
        "other_layers": [],
    }
    for blk in sorted(layer_moe):
        info = layer_moe[blk]
        gt = info["ffn_gate_exps.weight"]["type_id"]
        ut = info["ffn_up_exps.weight"]["type_id"]
        dt = info["ffn_down_exps.weight"]["type_id"]
        if gt == 12 and ut == 12 and dt == 13:
            quant_mix["w13_q4k_w2_q5k_layers"].append(blk)
        elif gt == 12 and ut == 12 and dt == 14:
            quant_mix["w13_q4k_w2_q6k_layers"].append(blk)
        elif gt == 13 and ut == 13 and dt == 13:
            quant_mix["w13_q5k_w2_q5k_layers"].append(blk)
        elif gt == 13 and ut == 13 and dt == 14:
            quant_mix["w13_q5k_w2_q6k_layers"].append(blk)
        else:
            quant_mix["other_layers"].append({"blk": blk, "gate": gt, "up": ut, "down": dt})

    # Per-rank VRAM budget estimate (in-place GGUF K-quants: 0 repack bytes!)
    n_w13_q4k = len(quant_mix["w13_q4k_w2_q5k_layers"]) + len(quant_mix["w13_q4k_w2_q6k_layers"])
    n_w13_q5k = len(quant_mix["w13_q5k_w2_q5k_layers"]) + len(quant_mix["w13_q5k_w2_q6k_layers"])
    n_w2_q5k = len(quant_mix["w13_q4k_w2_q5k_layers"]) + len(quant_mix["w13_q5k_w2_q5k_layers"])
    n_w2_q6k = len(quant_mix["w13_q4k_w2_q6k_layers"]) + len(quant_mix["w13_q5k_w2_q6k_layers"])
    w13_q4k_bytes_per_rank = num_experts * (2 * inter_local) * (hidden_size // 256) * 144
    w13_q5k_bytes_per_rank = num_experts * (2 * inter_local) * (hidden_size // 256) * 176
    w2_q6k_bytes_per_rank = num_experts * hidden_size * (inter_local // 256) * 210
    w2_q5k_bytes_per_rank = num_experts * hidden_size * (inter_local // 256) * 176
    moe_weights_per_rank = (
        n_w13_q4k * w13_q4k_bytes_per_rank
        + n_w13_q5k * w13_q5k_bytes_per_rank
        + n_w2_q5k * w2_q5k_bytes_per_rank
        + n_w2_q6k * w2_q6k_bytes_per_rank
    )
    # Approximate total model weights per rank (total_size / 2 + small replicated norms/embeddings)
    approx_model_per_rank = total_size // 2 + 512 * 1024 * 1024
    usable_vram_per_mi50 = 32 * 1024**3  # 32 GiB MI50

    return {
        "schema_version": 1,
        "status": "PROVISIONAL_CPU_FREEZE_PENDING_LIVE_GPU_TRACE",
        "model_alias": "qwen4-35b",
        "architecture": meta.get("general.architecture"),
        "shards": shard_info,
        "total_checkpoint_bytes": total_size,
        "tokenizer": {
            "model": meta.get("tokenizer.ggml.model"),
            "pre": meta.get("tokenizer.ggml.pre"),
            "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
            "padding_token_id": meta.get("tokenizer.ggml.padding_token_id"),
            "chat_template": meta.get("tokenizer.chat_template"),
        },
        "target_operator": {
            "vllm_entrypoint": "vllm.model_executor.layers.quantization.gguf.GGUFMoEMethod.apply",
            "vllm_op": "vllm.model_executor.layers.quantization.gguf._fused_moe_gguf",
            "vegajet_kernels": [
                "vj_q4x_fp16_to_q8",
                "vj_q4x_gemv_q4k",
                "vj_q4x_gemv_q5k",
                "vj_q4x_gemv_q6k",
                "vj_q4x_silu_mul_quant_q8",
                "vj_q4x_moe_weighted_sum",
            ],
            "in_place_raw_ggml": True,
            "repack_overhead_bytes": 0,
            "activation": "silu",
            "supported_weight_types": [12, 13, 14],
            "supported_m_range": [1, 4],
            "tp_size": tp_size,
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "num_experts": num_experts,
            "top_k": top_k,
            "intermediate_size_full": inter_full,
            "intermediate_size_per_partition": inter_local,
            "local_shapes_tp2": {
                "x": ["M", hidden_size],
                "topk_ids": ["M", top_k],
                "topk_weights": ["M", top_k],
                "w13_qweight_logical": [num_experts, 2 * inter_local, hidden_size],
                "w13_qweight_bytes_q4k": [num_experts, 2 * inter_local, (hidden_size // 256) * 144],
                "w13_qweight_bytes_q5k": [num_experts, 2 * inter_local, (hidden_size // 256) * 176],
                "w2_qweight_logical": [num_experts, hidden_size, inter_local],
                "w2_qweight_bytes_q6k": [num_experts, hidden_size, (inter_local // 256) * 210],
                "w2_qweight_bytes_q5k": [num_experts, hidden_size, (inter_local // 256) * 176],
                "output": ["M", hidden_size],
            },
            "quant_mix": {
                "w13_q4k_w2_q5k_count": len(quant_mix["w13_q4k_w2_q5k_layers"]),
                "w13_q4k_w2_q6k_count": len(quant_mix["w13_q4k_w2_q6k_layers"]),
                "w13_q5k_w2_q5k_count": len(quant_mix["w13_q5k_w2_q5k_layers"]),
                "w13_q5k_w2_q6k_count": len(quant_mix["w13_q5k_w2_q6k_layers"]),
                "other_count": len(quant_mix["other_layers"]),
                "w13_q4k_total": n_w13_q4k,
                "w13_q5k_total": n_w13_q5k,
                "w2_q5k_total": n_w2_q5k,
                "w2_q6k_total": n_w2_q6k,
                "w13_q4k_w2_q5k_layers": quant_mix["w13_q4k_w2_q5k_layers"],
                "w13_q4k_w2_q6k_layers": quant_mix["w13_q4k_w2_q6k_layers"],
                "w13_q5k_w2_q5k_layers": quant_mix["w13_q5k_w2_q5k_layers"],
                "w13_q5k_w2_q6k_layers": quant_mix["w13_q5k_w2_q6k_layers"],
            },
        },
        "vram_budget_per_rank_tp2": {
            "card_vram_bytes": usable_vram_per_mi50,
            "moe_weights_bytes": moe_weights_per_rank,
            "approx_total_model_bytes": approx_model_per_rank,
            "vegajet_repack_bytes": 0,
            "vegajet_workspace_bytes_m4": 4 * top_k * (2 * inter_local * 4 + hidden_size * 4) + 65536,
            "estimated_headroom_for_kv_and_graphs_bytes": usable_vram_per_mi50 - approx_model_per_rank,
            "fits_32gib_mi50": approx_model_per_rank < int(0.85 * usable_vram_per_mi50),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/srv/ai/models/qwen/qwen4-35b-a3b/unsloth/UD-Q4_K_XL"),
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = scan_model_dir(args.model_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Wrote fixture to {args.out}")
    op = data["target_operator"]
    vb = data["vram_budget_per_rank_tp2"]
    print(
        f"  arch={data['architecture']} layers={op['num_layers']} "
        f"Q4K/Q6K={op['quant_mix']['w13_q4k_w2_q6k_count']} "
        f"Q5K/Q5K={op['quant_mix']['w13_q5k_w2_q5k_count']} "
        f"other={op['quant_mix']['other_count']}"
    )
    print(
        f"  TP2 per-rank: MoE={vb['moe_weights_bytes']/1e9:.2f} GB, "
        f"approx_model={vb['approx_total_model_bytes']/1e9:.2f} GB, "
        f"repack=0 B, headroom={vb['estimated_headroom_for_kv_and_graphs_bytes']/1e9:.2f} GB, "
        f"fits_32GiB={vb['fits_32gib_mi50']}"
    )


if __name__ == "__main__":
    main()
