"""TorchSpec v2 proven English presets and descriptor-driven VegaJet fleet registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_FLEET_PATH = CONFIGS_DIR / "vegajet_fleet.yaml"


@dataclass(frozen=True)
class TrainingPreset:
    """Winning hyperparameters distilled from TorchSpec v2 ablations (English-only)."""

    name: str
    algorithm: str  # dflash | dflash2 | dspark | dfly21 | mtp_depth
    block_size: int
    num_anchors: int
    epochs: int
    learning_rate: float
    min_lr: float
    warmup_ratio: float
    lr_decay_style: str  # linear recommended by TorchSpec v2
    max_grad_norm: float
    weight_decay: float
    qat_scheme: str
    expert_qat_scheme: str | None = None
    expert_lr_multiplier: float = 1.0
    freeze_router: bool = False
    continual_lr_scale: float = 0.3
    loss_decay_gamma: float = 4.0
    ce_loss_alpha: float = 0.1
    l1_loss_alpha: float = 0.9
    confidence_head_alpha: float = 1.0
    selector_loss_alpha: float = 1.0
    batch_size: int = 1
    grad_accum: int = 4
    language: str = "en"
    notes: str = ""


# Directly encodes LightSeek's TorchSpec v2 winning recipes:
# - 512 anchors + 4..10 epochs + linear LR decay (reusing captured hidden states every epoch)
# - MoE drafts: 10x Expert LR (never 20x/30x, which diverged even with frozen router)
# - QAT matching exact VegaJet deployed bit-widths
FLEET_PRESETS: dict[str, TrainingPreset] = {
    "ds41_dspark_english": TrainingPreset(
        name="ds41_dspark_english",
        algorithm="dspark",
        block_size=7,
        num_anchors=512,
        epochs=4,
        learning_rate=1e-4,
        min_lr=1e-5,
        warmup_ratio=0.05,
        lr_decay_style="linear",
        max_grad_norm=0.5,
        weight_decay=0.01,
        qat_scheme="fp8_e4m3_e8m0",
        expert_qat_scheme="w4_g32",
        expert_lr_multiplier=10.0,
        freeze_router=False,
        continual_lr_scale=0.3,
        loss_decay_gamma=4.0,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_head_alpha=1.0,
        notes="DeepSeek-V4.1-Flash DSpark (10x Expert LR, FP8+W4 QAT, 4 epochs linear decay).",
    ),
    "ds41_dspark_q2_english": TrainingPreset(
        name="ds41_dspark_q2_english",
        algorithm="dspark",
        block_size=7,
        num_anchors=512,
        epochs=6,
        learning_rate=8e-5,
        min_lr=8e-6,
        warmup_ratio=0.05,
        lr_decay_style="linear",
        max_grad_norm=0.5,
        weight_decay=0.01,
        qat_scheme="fp8_e4m3_e8m0",
        expert_qat_scheme="vj_q2_dot8",
        expert_lr_multiplier=10.0,
        freeze_router=True,
        continual_lr_scale=0.25,
        loss_decay_gamma=4.0,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_head_alpha=1.0,
        notes="Stage-3 DS4.1 DSpark with VJ_Q2_DOT8 QAT experts + frozen router + 10x Expert LR.",
    ),
    "hy41_dfly21_english": TrainingPreset(
        name="hy41_dfly21_english",
        algorithm="dfly21",
        block_size=7,
        num_anchors=512,
        epochs=6,
        learning_rate=1e-4,
        min_lr=1e-5,
        warmup_ratio=0.08,
        lr_decay_style="linear",
        max_grad_norm=0.5,
        weight_decay=0.01,
        qat_scheme="q8_0",
        expert_qat_scheme=None,
        expert_lr_multiplier=1.0,
        freeze_router=False,
        continual_lr_scale=0.3,
        loss_decay_gamma=4.0,
        ce_loss_alpha=0.15,
        l1_loss_alpha=0.85,
        confidence_head_alpha=1.0,
        notes="Hy4.1 Flash DFly2.1 on Unbound overlay (exact ggml Q8_0 QAT, 512 anchors, linear decay).",
    ),
    "qwen4_dflash2_english": TrainingPreset(
        name="qwen4_dflash2_english",
        algorithm="dflash2",
        block_size=16,
        num_anchors=512,
        epochs=10,
        learning_rate=2e-4,
        min_lr=2e-5,
        warmup_ratio=0.05,
        lr_decay_style="linear",
        max_grad_norm=0.5,
        weight_decay=0.01,
        qat_scheme="q8_0",
        expert_qat_scheme=None,
        expert_lr_multiplier=1.0,
        freeze_router=False,
        continual_lr_scale=0.3,
        loss_decay_gamma=7.0,
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.0,
        confidence_head_alpha=0.0,
        selector_loss_alpha=1.0,
        notes="Qwen4-35B-A3B DFlash2 low-concurrency (N<=8) English preset (512 anchors, 10 epochs).",
    ),
    "mtp_depth3_english": TrainingPreset(
        name="mtp_depth3_english",
        algorithm="mtp_depth",
        block_size=3,
        num_anchors=512,
        epochs=6,
        learning_rate=1e-4,
        min_lr=1e-5,
        warmup_ratio=0.08,
        lr_decay_style="linear",
        max_grad_norm=0.5,
        weight_decay=0.01,
        qat_scheme="q8_0",
        expert_qat_scheme=None,
        expert_lr_multiplier=1.0,
        freeze_router=False,
        continual_lr_scale=0.3,
        loss_decay_gamma=2.0,
        ce_loss_alpha=0.2,
        l1_loss_alpha=0.8,
        confidence_head_alpha=0.0,
        notes="Pure-PyTorch depth-3 unrolled MTP preset (Qwen4 blk.40 / future Nano opt-in).",
    ),
}


@dataclass(frozen=True)
class EngineDescriptor:
    """Descriptor-driven contract for a VegaJet engine (zero hardcoded model branches)."""

    engine_id: str
    display_name: str
    preset: str
    algorithm: str
    repack_format: str
    live_command: str
    draft_bf16_path: str | None = None
    draft_quant_path: str | None = None
    target_model_path: str | None = None
    aux_layer_ids: tuple[int, ...] = ()
    hidden_size: int = 3072
    vocab_size: int = 120832
    capture_format: str = "vjhs"  # vjhs | ds41_npz | http_openai
    overlay_env_var: str | None = None
    read_only_workspace: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def get_preset(name: str) -> TrainingPreset:
    if name not in FLEET_PRESETS:
        raise KeyError(f"Unknown preset {name!r}; available: {sorted(FLEET_PRESETS)}")
    return FLEET_PRESETS[name]


def load_fleet_registry(path: str | Path | None = None) -> dict[str, EngineDescriptor]:
    cfg_path = Path(path) if path is not None else DEFAULT_FLEET_PATH
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    out: dict[str, EngineDescriptor] = {}
    for eid, entry in (raw.get("engines") or {}).items():
        out[eid] = EngineDescriptor(
            engine_id=eid,
            display_name=entry["display_name"],
            preset=entry["preset"],
            algorithm=entry["algorithm"],
            repack_format=entry["repack_format"],
            live_command=entry["live_command"],
            draft_bf16_path=entry.get("draft_bf16_path"),
            draft_quant_path=entry.get("draft_quant_path"),
            target_model_path=entry.get("target_model_path"),
            aux_layer_ids=tuple(int(x) for x in (entry.get("aux_layer_ids") or ())),
            hidden_size=int(entry.get("hidden_size", 3072)),
            vocab_size=int(entry.get("vocab_size", 120832)),
            capture_format=entry.get("capture_format", "vjhs"),
            overlay_env_var=entry.get("overlay_env_var"),
            read_only_workspace=bool(entry.get("read_only_workspace", False)),
            extra=dict(entry.get("extra") or {}),
        )
    return out
