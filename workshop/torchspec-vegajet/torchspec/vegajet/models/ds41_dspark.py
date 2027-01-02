"""DeepSeek-V4.1-Flash DSpark 23-plane overlay contract (core/ds41_dspark_draft_overlay.hpp)."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# Exact 23-plane contract enforced by vegajet::vmengine::overlay_dspark_draft()
DS41_OVERLAY_FP8_PROJECTIONS: dict[str, tuple[int, int]] = {
    "mtp.0.main_proj": (5120, 15360),
    "mtp.0.attn.wq_a": (1280, 5120),
    "mtp.1.attn.wq_a": (1280, 5120),
    "mtp.2.attn.wq_a": (1280, 5120),
}

DS41_OVERLAY_BF16_PLANES: dict[str, tuple[int, ...]] = {
    "mtp.0.main_norm.weight": (5120,),
    "mtp.2.norm.weight": (5120,),
    "mtp.2.confidence_head.proj.weight": (1, 5376),
    "mtp.0.attn_norm.weight": (5120,),
    "mtp.0.ffn_norm.weight": (5120,),
    "mtp.0.attn.q_norm.weight": (1280,),
    "mtp.0.attn.kv_norm.weight": (512,),
    "mtp.1.attn_norm.weight": (5120,),
    "mtp.1.ffn_norm.weight": (5120,),
    "mtp.1.attn.q_norm.weight": (1280,),
    "mtp.1.attn.kv_norm.weight": (512,),
    "mtp.2.attn_norm.weight": (5120,),
    "mtp.2.ffn_norm.weight": (5120,),
    "mtp.2.attn.q_norm.weight": (1280,),
    "mtp.2.attn.kv_norm.weight": (512,),
}

DS41_OVERLAY_EXPECTED_PLANES: dict[str, tuple[str, tuple[int, ...]]] = {
    **{f"{k}.weight": ("F8_E4M3", shape) for k, shape in DS41_OVERLAY_FP8_PROJECTIONS.items()},
    **{
        f"{k}.scale": ("F8_E8M0", (shape[0] // 32, shape[1] // 32))
        for k, shape in DS41_OVERLAY_FP8_PROJECTIONS.items()
    },
    **{k: ("BF16", shape) for k, shape in DS41_OVERLAY_BF16_PLANES.items()},
}


def extract_ds41_overlay_weights(draft_model: nn.Module) -> dict[str, torch.Tensor]:
    """Map a TorchSpec K3DSparkModel / DSparkDraftModel state_dict to DS4.1 overlay keys."""
    sd = draft_model.state_dict()
    key_map = {
        "context_proj.weight": "mtp.0.main_proj.weight",
        "context_norm.weight": "mtp.0.main_norm.weight",
        "final_norm.weight": "mtp.2.norm.weight",
        "confidence_head.proj.weight": "mtp.2.confidence_head.proj.weight",
    }
    for i in range(3):
        key_map.update(
            {
                f"layers.{i}.self_attn.q_a_proj.weight": f"mtp.{i}.attn.wq_a.weight",
                f"layers.{i}.input_layernorm.weight": f"mtp.{i}.attn_norm.weight",
                f"layers.{i}.post_attention_layernorm.weight": f"mtp.{i}.ffn_norm.weight",
                f"layers.{i}.self_attn.q_a_layernorm.weight": f"mtp.{i}.attn.q_norm.weight",
                f"layers.{i}.self_attn.kv_a_layernorm.weight": f"mtp.{i}.attn.kv_norm.weight",
            }
        )
    out: dict[str, torch.Tensor] = {}
    for src_k, dst_k in key_map.items():
        if src_k in sd:
            out[dst_k] = sd[src_k].detach().cpu().contiguous()
        elif dst_k in sd:
            out[dst_k] = sd[dst_k].detach().cpu().contiguous()
    return out


def verify_ds41_overlay_safetensors(path: str | Path) -> dict[str, Any]:
    """Strictly verify a safetensors file against core/ds41_dspark_draft_overlay.hpp (23 planes)."""
    p = Path(path)
    with p.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
    header.pop("__metadata__", None)

    errors: list[str] = []
    found = set(header.keys())
    expected = set(DS41_OVERLAY_EXPECTED_PLANES.keys())
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    if missing:
        errors.append(f"missing planes: {missing}")
    if extra:
        errors.append(f"unexpected planes: {extra}")

    for name, (exp_dtype, exp_shape) in DS41_OVERLAY_EXPECTED_PLANES.items():
        if name not in header:
            continue
        info = header[name]
        if info.get("dtype") != exp_dtype:
            errors.append(f"{name}: dtype {info.get('dtype')} != {exp_dtype}")
        if tuple(info.get("shape", ())) != exp_shape:
            errors.append(f"{name}: shape {tuple(info.get('shape', ()))} != {exp_shape}")
        a, b = info["data_offsets"]
        elem_b = 2 if exp_dtype == "BF16" else 1
        n_elems = 1
        for d in exp_shape:
            n_elems *= d
        if (b - a) != n_elems * elem_b:
            errors.append(f"{name}: byte size {b - a} != {n_elems * elem_b}")

    return {"ok": not errors, "plane_count": len(header), "errors": errors}
