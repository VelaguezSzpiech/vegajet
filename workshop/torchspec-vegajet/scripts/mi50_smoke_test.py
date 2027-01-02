#!/usr/bin/env python3
"""Single-card MI50 (ROCm 6.3 gfx906) 5-step forward+backward+QAT smoke test.

Generates 8 synthetic TorchSpec offline samples (v1 `pt` schema) and runs 5
forward+backward+optimizer steps with STE QAT on one MI50 card (NO target
backbone loaded — only tiny draft + frozen target head). Verifies:
  - finite loss that strictly decreases over 5 steps
  - zero NaNs / zero HIP errors
  - peak VRAM < 24 GiB
  - measured steps/sec
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch

from torchspec.offline.dataset import OfflineDataset
from torchspec.vegajet.trainer import TrainConfig, VegaJetOfflineTrainer


def make_synthetic_offline_dataset(
    root: Path,
    *,
    num_train: int = 8,
    num_eval: int = 2,
    seq_len: int = 512,
    num_aux_layers: int = 3,
    hidden_size: int = 1024,
    vocab_size: int = 4096,
    aux_layer_ids: list[int] = [1, 16, 31],
) -> None:
    if root.exists():
        shutil.rmtree(root)
    ds = OfflineDataset(
        root,
        create=True,
        last_hidden_states_prenorm=False,
        storage="pt",
        capture={
            "target_model_path": "synthetic-vegajet-smoke",
            "aux_hidden_states_layers": aux_layer_ids,
            "store_last_hidden_states": True,
            "engine": {"type": "vegajet", "layer_limit": None, "extra_args": {}},
        },
    )
    gen = torch.Generator(device="cpu").manual_seed(42)
    # Create structured synthetic patterns so draft model can genuinely learn and decrease loss
    base_pattern = torch.randint(16, vocab_size, (seq_len,), generator=gen, dtype=torch.int64)
    for split, count in (("train", num_train), ("eval", num_eval)):
        for i in range(count):
            # Mix deterministic learnable structure + mild per-sample variation
            ids = base_pattern.clone()
            flip = torch.rand(seq_len, generator=gen) < 0.08
            ids[flip] = torch.randint(16, vocab_size, (int(flip.sum()),), generator=gen)
            # Encode token signal smoothly into target hidden states
            hs_base = torch.randn((seq_len, hidden_size), generator=gen, dtype=torch.bfloat16) * 0.25
            tok_phase = (ids.float().unsqueeze(-1) % 64.0) / 64.0
            hs_base = (hs_base.float() + 0.5 * tok_phase).to(torch.bfloat16)
            hs = torch.cat([hs_base] * num_aux_layers, dim=-1).contiguous()
            last_hs = hs_base.clone()
            ds.append(
                split,
                data_id=f"{split}_{i:04d}",
                tensors={
                    "input_ids": ids,
                    "hidden_states": hs,
                    "last_hidden_states": last_hs,
                },
                packed_loss_mask=f"32,{seq_len - 32}",
                metadata={"language": "en", "domain": "coding"},
            )


def run_case(name: str, cfg: TrainConfig, tmp_root: Path) -> dict:
    print(f"\n=== SMOKE CASE: {name} ===", flush=True)
    t0 = time.perf_counter()
    trainer = VegaJetOfflineTrainer(cfg)
    summary = trainer.train()
    dt = time.perf_counter() - t0
    ok = (
        summary["steps_completed"] == cfg.max_steps
        and summary["loss_decreased"]
        and summary["within_vram_budget"]
        and math.isfinite(summary["final_loss"])
    )
    result = {
        "case": name,
        "pass": ok,
        "steps": summary["steps_completed"],
        "initial_loss": round(summary["initial_loss"], 4),
        "final_loss": round(summary["final_loss"], 4),
        "steps_per_sec": round(summary["steps_per_sec"], 3),
        "peak_vram_gib": round(summary["peak_vram_gib"], 3),
        "wall_sec": round(dt, 2),
        "qat": summary["setup"]["qat"],
        "eval": summary["eval"],
    }
    print(f"RESULT {name}: {json.dumps(result)}", flush=True)
    if not ok:
        raise RuntimeError(f"Smoke case {name} FAILED: {result}")
    return result


def main() -> None:
    assert torch.cuda.is_available(), "No ROCm/CUDA GPU visible! Run inside gpuq."
    dev_name = torch.cuda.get_device_name(0)
    print(
        f"GPU: {dev_name} | torch={torch.__version__} | hip={getattr(torch.version, 'hip', None)}",
        flush=True,
    )
    tmp_root = Path(tempfile.mkdtemp(prefix="torchspec_mi50_smoke_"))
    try:
        data_dir = tmp_root / "offline_ds"
        make_synthetic_offline_dataset(data_dir)

        results = []

        # Case 1: DSpark MoE (3L, 16E top-4, 10x Expert LR, FP8+W4 QAT, 128 anchors, B=7)
        dspark_cfg = TrainConfig(
            algorithm="dspark",
            offline_data_path=str(data_dir),
            output_dir=str(tmp_root / "out_dspark"),
            draft_config_dict={
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "vocab_size": 4096,
                "mask_token_id": 1,
                "num_target_layers": 3,
                "target_hidden_size": 1024,
                "target_num_hidden_layers": 36,
                "target_layer_ids": [1, 16, 31],
                "markov_rank": 64,
                "enable_confidence_head": True,
                "enable_moe": True,
                "n_routed_experts": 16,
                "num_experts_per_tok": 4,
                "moe_intermediate_size": 512,
                "n_shared_experts": 1,
            },
            block_size=7,
            num_anchors=128,
            max_steps=5,
            grad_accum=2,
            learning_rate=1e-4,
            min_lr=2e-5,
            warmup_ratio=0.0,
            lr_decay_style="linear",
            expert_lr_multiplier=10.0,
            freeze_router=False,
            qat_scheme="fp8_e4m3_e8m0",
            expert_qat_scheme="w4_g32",
            ce_loss_alpha=0.2,
            l1_loss_alpha=0.8,
            confidence_head_alpha=1.0,
            dtype="bfloat16",
            device="cuda",
        )
        results.append(run_case("dspark_moe_fp8_w4_qat", dspark_cfg, tmp_root))
        torch.cuda.empty_cache()

        # Case 2: DFlash2 GQA with YaRN RoPE scaling + Q8_0 QAT (512 anchors, B=8)
        dflash2_cfg = TrainConfig(
            algorithm="dflash2",
            offline_data_path=str(data_dir),
            output_dir=str(tmp_root / "out_dflash2"),
            draft_config_dict={
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "vocab_size": 4096,
                "mask_token_id": 1,
                "target_num_hidden_layers": 36,
                "target_layer_ids": [1, 16, 31],
                "attention_mode": "gqa",
                "block_size": 8,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 64,
                "selector_top_k": 16,
                "rope_parameters": {
                    "rope_type": "yarn",
                    "rope_theta": 1000000.0,
                    "factor": 4.0,
                    "original_max_position_embeddings": 32768,
                },
            },
            block_size=8,
            num_anchors=256,
            max_steps=5,
            grad_accum=2,
            learning_rate=1e-3,
            min_lr=1e-4,
            warmup_ratio=0.0,
            lr_decay_style="linear",
            qat_scheme="q8_0",
            ce_loss_alpha=1.0,
            l1_loss_alpha=0.0,
            selector_loss_alpha=1.0,
            dtype="bfloat16",
            device="cuda",
        )
        results.append(run_case("dflash2_yarn_q8_qat", dflash2_cfg, tmp_root))

        print("\n=== ALL MI50 SMOKE TESTS PASSED ===")
        print(json.dumps({"gpu": dev_name, "verdict": "PASS", "cases": results}, indent=2))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
