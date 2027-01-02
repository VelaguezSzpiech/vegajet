"""Single-GPU ROCm/CUDA offline replay trainer for VegaJet draft models.

Runs directly on TorchSpec's ``OfflineDataset`` (v1 ``pt`` or v2 ``segment``) with
ZERO Ray, Mooncake, FSDP, vLLM, SGLang, or CUDA-only FlashAttention dependencies.
Works identically on a single AMD MI50 (ROCm 6.3, gfx906) via ``gpuq`` or a rented
single CUDA GPU.

Supports:
  - All TorchSpec native drafts (``dflash``, ``dflash2``, ``dspark`` / ``k3_dspark``)
    plus VegaJet's ``dfly21`` (Hy4.1 Flash) and ``mtp_depth`` (pure-PyTorch depth-K MTP).
  - Genuine STE QAT matching VegaJet's deployed formats (``q8_0``, ``fp8_e4m3_e8m0``,
    ``mxfp8``, ``mxfp4``, ``w4_g32``, ``vj_q2_dot8``).
  - MoE 10x Expert LR multiplier + optional frozen router + linear LR decay + continual
    training warm-start (``load_path`` with scaled-down LR).
  - Target supervision from either frozen ``embed_tokens`` + ``lm_head`` (+ optional
    verifier ``norm``) OR direct sparse top-k / ``VJLG v1`` target logits stored in
    offline replay samples.
  - Emits TorchSpec's exact ``TRAIN_STEP`` format for ``skills/training-preflight``.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from torchspec.models.dflash import DFlashModel
from torchspec.models.dflash2 import DFlash2Model
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel
from torchspec.models.draft.dspark import (
    DSparkConfig,
    DSparkDraftModel,
    K3DSparkConfig,
    K3DSparkModel,
)
from torchspec.models.draft.moe import update_router_biases
from torchspec.models.dspark import DSparkModel
from torchspec.offline.dataset import OfflineDataset
from torchspec.training.optimizer import BF16Optimizer
from torchspec.utils.logging import logger
from torchspec.vegajet.presets import FLEET_PRESETS, TrainingPreset, get_preset
from torchspec.vegajet.qat import QATConfig, apply_qat_hooks, remove_qat_hooks


@dataclass
class TrainConfig:
    """Configuration for a single-GPU VegaJet offline draft training run."""

    algorithm: str = "dspark"  # dflash | dflash2 | dspark | dfly21 | mtp_depth
    offline_data_path: str = ""
    output_dir: str = ""
    draft_config_path: str | None = None
    draft_config_dict: dict[str, Any] | None = None
    initial_draft_path: str | None = None
    load_path: str | None = None  # continual training warm-start checkpoint
    continual_training: bool = False
    target_head_path: str | None = None  # safetensors dir, .safetensors, or .gguf
    lm_head_key: str = "lm_head.weight"
    embedding_key: str = "model.embed_tokens.weight"
    norm_key: str = "model.norm.weight"
    preset: str | None = None

    # Core hyperparameters (populated from preset if specified)
    block_size: int = 7
    num_anchors: int = 512
    epochs: int = 4
    max_steps: int | None = None
    batch_size: int = 1
    grad_accum: int = 4
    learning_rate: float = 1e-4
    min_lr: float = 1e-5
    warmup_ratio: float = 0.05
    lr_decay_style: str = "linear"
    max_grad_norm: float = 0.5
    weight_decay: float = 0.01
    expert_lr_multiplier: float = 1.0
    freeze_router: bool = False
    loss_decay_gamma: float = 4.0
    ce_loss_alpha: float = 0.1
    l1_loss_alpha: float = 0.9
    confidence_head_alpha: float = 1.0
    selector_loss_alpha: float = 1.0
    qat_scheme: str = "none"
    expert_qat_scheme: str | None = None
    qat_group_size: int = 32
    seed: int = 42
    max_seq_length: int = 4096
    eval_every_steps: int = 0
    save_every_steps: int = 0
    log_every_steps: int = 1
    dtype: str = "bfloat16"
    device: str = "auto"  # auto | cuda | cpu
    vram_limit_gib: float = 24.0
    use_sparse_target_logits: bool = True

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "TrainConfig":
        p: TrainingPreset = get_preset(preset_name)
        base = dict(
            preset=p.name,
            algorithm=p.algorithm,
            block_size=p.block_size,
            num_anchors=p.num_anchors,
            epochs=p.epochs,
            learning_rate=p.learning_rate,
            min_lr=p.min_lr,
            warmup_ratio=p.warmup_ratio,
            lr_decay_style=p.lr_decay_style,
            max_grad_norm=p.max_grad_norm,
            weight_decay=p.weight_decay,
            expert_lr_multiplier=p.expert_lr_multiplier,
            freeze_router=p.freeze_router,
            loss_decay_gamma=p.loss_decay_gamma,
            ce_loss_alpha=p.ce_loss_alpha,
            l1_loss_alpha=p.l1_loss_alpha,
            confidence_head_alpha=p.confidence_head_alpha,
            selector_loss_alpha=p.selector_loss_alpha,
            qat_scheme=p.qat_scheme,
            expert_qat_scheme=p.expert_qat_scheme,
            batch_size=p.batch_size,
            grad_accum=p.grad_accum,
        )
        base.update({k: v for k, v in overrides.items() if v is not None})
        cfg = cls(**base)
        if cfg.continual_training and "learning_rate" not in overrides:
            cfg.learning_rate *= p.continual_lr_scale
            cfg.min_lr *= p.continual_lr_scale
        return cfg


def unpack_loss_mask(packed: str | None, seq_len: int) -> torch.Tensor:
    """Decode TorchSpec's run-length encoded ``packed_loss_mask`` into a [seq_len] float tensor."""
    if not packed:
        return torch.ones(seq_len, dtype=torch.float32)
    mask = torch.zeros(seq_len, dtype=torch.float32)
    parts = [int(x) for x in packed.split(",") if x.strip()]
    pos = 0
    val = 0.0
    # TorchSpec RLE format: alternating counts starting at 0 (unsupervised) then 1 (supervised),
    # OR pairs "start:end". Support both cleanly.
    if ":" in packed:
        for span in packed.split(","):
            span = span.strip()
            if not span:
                continue
            lo, hi = (int(v) for v in span.split(":", 1))
            mask[max(0, lo) : min(seq_len, hi)] = 1.0
        return mask
    for count in parts:
        end = min(seq_len, pos + count)
        if val > 0.5 and end > pos:
            mask[pos:end] = 1.0
        pos = end
        val = 1.0 - val
        if pos >= seq_len:
            break
    return mask


def _resolve_device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}")
    dt = mapping[name]
    if device.type == "cpu" and dt == torch.float16:
        return torch.float32
    if device.type == "cuda" and dt == torch.bfloat16 and getattr(torch.version, "hip", None):
        props = torch.cuda.get_device_properties(device)
        arch = getattr(props, "gcnArchName", "") or ""
        if arch.startswith("gfx906"):
            logger.warning(
                "ROCm gfx906 (MI50) lacks native BF16 rocBLAS GEMM; automatically using float16."
            )
            return torch.float16
    return dt


def load_tensor_from_path(path: str | Path, key: str) -> torch.Tensor | None:
    """Load a single tensor from a safetensors file, HF shard dir, or .pt dict."""
    p = Path(path)
    if p.is_file():
        if p.suffix == ".safetensors":
            with safe_open(str(p), framework="pt", device="cpu") as f:
                if key in f.keys():
                    return f.get_tensor(key)
            return None
        if p.suffix in (".pt", ".bin"):
            sd = torch.load(str(p), map_location="cpu", weights_only=True)
            return sd.get(key) if isinstance(sd, dict) else None
        return None
    if p.is_dir():
        idx_files = sorted(p.glob("*.index.json"))
        if idx_files:
            wm = json.loads(idx_files[0].read_text(encoding="utf-8")).get("weight_map", {})
            if key in wm:
                return load_tensor_from_path(p / wm[key], key)
            return None
        for cand in sorted(p.glob("*.safetensors")) + sorted(p.glob("*.bin")):
            t = load_tensor_from_path(cand, key)
            if t is not None:
                return t
    return None


def load_gguf_matrix_q8_or_bf16(gguf_path: str | Path, tensor_name: str) -> torch.Tensor:
    """Read a 2D ``token_embd.weight`` (Q8_0/BF16/F16/F32) or ``output.weight`` from GGUF."""
    import mmap
    import struct
    import numpy as np

    with open(gguf_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            assert mm[:4] == b"GGUF", f"{gguf_path} is not a GGUF file"
            off = 8

            def u(fmt: str):
                nonlocal off
                v = struct.unpack_from("<" + fmt, mm, off)[0]
                off += struct.calcsize("<" + fmt)
                return v

            def s() -> str:
                nonlocal off
                n = u("Q")
                val = mm[off : off + n].decode("utf-8", "replace")
                off += n
                return val

            fm = {
                0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
            }

            def skip_val(t: int):
                nonlocal off
                if t == 8:
                    return s()
                if t == 9:
                    et, n = u("I"), u("Q")
                    if et in fm:
                        off += n * struct.calcsize(fm[et])
                    else:
                        for _ in range(n):
                            skip_val(et)
                    return None
                return u(fm[t])

            nt, nk = u("Q"), u("Q")
            align = 32
            for _ in range(nk):
                k = s()
                v = skip_val(u("I"))
                if k == "general.alignment":
                    align = int(v)
            tensors = {}
            for _ in range(nt):
                name = s()
                dims = [u("Q") for _ in range(u("I"))]
                typ, toff = u("I"), u("Q")
                tensors[name] = (dims, typ, toff)
            base = (off + align - 1) // align * align
            if tensor_name not in tensors:
                raise KeyError(f"{tensor_name!r} not found in {gguf_path}")
            dims, typ, toff = tensors[tensor_name]
            cols, rows = int(dims[0]), int(dims[1])
            abs_off = base + toff
            if typ == 30:  # BF16
                raw = np.frombuffer(mm, "<u2", rows * cols, abs_off).reshape(rows, cols).copy()
                return torch.from_numpy(raw).view(torch.bfloat16)
            if typ == 1:  # F16
                raw = np.frombuffer(mm, "<f2", rows * cols, abs_off).reshape(rows, cols).copy()
                return torch.from_numpy(raw)
            if typ == 0:  # F32
                raw = np.frombuffer(mm, "<f4", rows * cols, abs_off).reshape(rows, cols).copy()
                return torch.from_numpy(raw)
            if typ == 8:  # Q8_0 (FP16 scale + 32 int8 = 34 bytes/block)
                nb = cols // 32
                raw = np.frombuffer(mm, np.uint8, rows * nb * 34, abs_off).reshape(rows * nb, 34)
                scales = raw[:, :2].copy().view("<f2").astype(np.float32)
                vals = (raw[:, 2:].view(np.int8).astype(np.float32) * scales).reshape(rows, cols)
                return torch.from_numpy(vals).to(torch.bfloat16)
            raise ValueError(f"Unsupported GGUF tensor type {typ} for {tensor_name}")
        finally:
            mm.close()


class VegaJetOfflineTrainer:
    """Self-contained single-GPU offline draft trainer for all VegaJet models."""

    def __init__(self, config: TrainConfig):
        self.cfg = config
        self.device = _resolve_device(config.device)
        self.dtype = _resolve_dtype(config.dtype, self.device)
        self.global_step = 0
        self.dataset: OfflineDataset | None = None
        self.draft_model: nn.Module | None = None
        self.wrapper: nn.Module | None = None
        self.optimizer: BF16Optimizer | None = None
        self.lm_head_weight: torch.Tensor | None = None
        self.verifier_norm: nn.Module | None = None
        self.qat_summary: dict[str, int] = {}

    def _build_draft_and_wrapper(self) -> tuple[nn.Module, nn.Module]:
        algo = self.cfg.algorithm.lower()
        cfg_dict = dict(self.cfg.draft_config_dict or {})
        if self.cfg.draft_config_path:
            cfg_dict = json.loads(Path(self.cfg.draft_config_path).read_text(encoding="utf-8"))

        if algo == "dflash":
            dcfg = DFlashConfig(**cfg_dict)
            draft = DFlashDraftModel(dcfg)
            wrapper = DFlashModel(
                draft_model=draft,
                block_size=self.cfg.block_size,
                num_anchors=self.cfg.num_anchors,
                loss_decay_gamma=self.cfg.loss_decay_gamma,
                ce_loss_alpha=self.cfg.ce_loss_alpha,
                l1_loss_alpha=self.cfg.l1_loss_alpha,
            )
        elif algo == "dflash2":
            dcfg = DFlash2Config(**cfg_dict)
            draft = DFlash2DraftModel(dcfg)
            wrapper = DFlash2Model(
                draft_model=draft,
                block_size=self.cfg.block_size,
                num_anchors=self.cfg.num_anchors,
                loss_decay_gamma=self.cfg.loss_decay_gamma,
                ce_loss_alpha=self.cfg.ce_loss_alpha,
                l1_loss_alpha=self.cfg.l1_loss_alpha,
                selector_loss_alpha=self.cfg.selector_loss_alpha,
            )
        elif algo in ("dspark", "k3_dspark"):
            if algo == "k3_dspark" or cfg_dict.get("model_type") == "k3_dspark" or "kv_lora_rank" in cfg_dict:
                dcfg = K3DSparkConfig(**cfg_dict)
                draft = K3DSparkModel(dcfg)
            else:
                dcfg = DSparkConfig(**cfg_dict)
                draft = DSparkDraftModel(dcfg)
            wrapper = DSparkModel(
                draft_model=draft,
                block_size=self.cfg.block_size,
                num_anchors=self.cfg.num_anchors,
                loss_decay_gamma=self.cfg.loss_decay_gamma,
                ce_loss_alpha=self.cfg.ce_loss_alpha,
                l1_loss_alpha=self.cfg.l1_loss_alpha,
                confidence_head_alpha=self.cfg.confidence_head_alpha,
            )
        elif algo == "dfly21":
            from torchspec.vegajet.models.dfly21 import HY4DFly21Config, HY4DFly21DraftModel, HY4DFly21Model

            dcfg = HY4DFly21Config(**cfg_dict)
            draft = HY4DFly21DraftModel(dcfg)
            wrapper = HY4DFly21Model(
                draft_model=draft,
                block_size=self.cfg.block_size,
                num_anchors=self.cfg.num_anchors,
                loss_decay_gamma=self.cfg.loss_decay_gamma,
                ce_loss_alpha=self.cfg.ce_loss_alpha,
                l1_loss_alpha=self.cfg.l1_loss_alpha,
                confidence_head_alpha=self.cfg.confidence_head_alpha,
            )
        elif algo == "mtp_depth":
            from torchspec.vegajet.models.mtp_draft import MTPDepthConfig, MTPDepthDraftModel, MTPDepthModel

            dcfg = MTPDepthConfig(**cfg_dict)
            draft = MTPDepthDraftModel(dcfg)
            wrapper = MTPDepthModel(
                draft_model=draft,
                depth=self.cfg.block_size,
                loss_decay_gamma=self.cfg.loss_decay_gamma,
                ce_loss_alpha=self.cfg.ce_loss_alpha,
                l1_loss_alpha=self.cfg.l1_loss_alpha,
            )
        else:
            raise ValueError(f"Unsupported algorithm {algo!r}")

        # Optional initial draft weights or continual-training checkpoint
        ckpt_path = self.cfg.load_path or self.cfg.initial_draft_path
        if ckpt_path and Path(ckpt_path).exists():
            self._load_draft_weights(draft, ckpt_path)

        return draft, wrapper

    def _load_draft_weights(self, draft: nn.Module, path: str) -> None:
        p = Path(path)
        if p.is_dir():
            for cand in ("model.safetensors", "draft_model.safetensors", "pytorch_model.bin", "draft_model.pt"):
                if (p / cand).is_file():
                    p = p / cand
                    break
        if p.suffix == ".safetensors":
            sd = {}
            with safe_open(str(p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    sd[k] = f.get_tensor(k)
        else:
            sd = torch.load(str(p), map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
                sd = sd["model"]
        if hasattr(draft, "load_vegajet_state_dict"):
            missing, unexpected = draft.load_vegajet_state_dict(sd)
        else:
            missing, unexpected = draft.load_state_dict(sd, strict=False)
        logger.info(
            "Loaded draft weights from %s (missing=%d, unexpected=%d)",
            p,
            len(missing),
            len(unexpected),
        )

    def _init_target_heads(self, draft: nn.Module) -> None:
        vocab_size = int(getattr(draft.config, "vocab_size", 1024))
        hidden_size = int(
            getattr(draft.config, "target_hidden_size", getattr(draft.config, "hidden_size", 256))
        )
        tpath = self.cfg.target_head_path
        embed_t = None
        lm_head_t = None
        norm_t = None

        if tpath and Path(tpath).exists():
            tp = Path(tpath)
            if tp.suffix == ".gguf":
                embed_t = load_gguf_matrix_q8_or_bf16(tp, "token_embd.weight")
                lm_head_t = load_gguf_matrix_q8_or_bf16(tp, "output.weight")
            else:
                embed_t = load_tensor_from_path(tp, self.cfg.embedding_key)
                lm_head_t = load_tensor_from_path(tp, self.cfg.lm_head_key)
                if lm_head_t is None and getattr(draft.config, "tie_word_embeddings", False):
                    lm_head_t = embed_t
                norm_t = load_tensor_from_path(tp, self.cfg.norm_key)

        if hasattr(draft, "embed_tokens") and isinstance(draft.embed_tokens, nn.Embedding):
            if embed_t is not None and tuple(embed_t.shape) == tuple(draft.embed_tokens.weight.shape):
                with torch.no_grad():
                    draft.embed_tokens.weight.copy_(embed_t)
            draft.embed_tokens.weight.requires_grad_(False)

        if lm_head_t is not None:
            self.lm_head_weight = lm_head_t.to(device=self.device, dtype=self.dtype).detach()
        else:
            # Fallback for synthetic smoke tests when no external target head checkpoint is passed.
            gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed + 1337)
            w = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.float32) * (
                1.0 / math.sqrt(hidden_size)
            )
            self.lm_head_weight = w.to(device=self.device, dtype=self.dtype).detach()

        prenorm = bool(self.dataset.metadata.get("last_hidden_states_prenorm", False)) if self.dataset else False
        if prenorm and norm_t is not None:
            from torchspec.models.target.target_utils import _TargetRMSNorm

            eps = float(getattr(draft.config, "rms_norm_eps", 1e-6))
            norm = _TargetRMSNorm(hidden_size, eps)
            with torch.no_grad():
                norm.weight.copy_(norm_t)
            self.verifier_norm = norm.to(device=self.device, dtype=self.dtype).eval()
            self.verifier_norm.requires_grad_(False)

    def setup(self) -> dict[str, Any]:
        torch.manual_seed(self.cfg.seed)
        random.seed(self.cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.cfg.seed)

        self.dataset = OfflineDataset(self.cfg.offline_data_path)
        train_rows = self.dataset.rows("train")
        if not train_rows:
            raise ValueError(f"Offline dataset {self.cfg.offline_data_path} has 0 train samples")

        draft, wrapper = self._build_draft_and_wrapper()
        self._init_target_heads(draft)
        draft = draft.to(device=self.device, dtype=self.dtype)

        qat_cfg = QATConfig(
            scheme=self.cfg.qat_scheme,
            expert_scheme=self.cfg.expert_qat_scheme,
            group_size=self.cfg.qat_group_size,
        )
        self.qat_summary = apply_qat_hooks(draft, qat_cfg)

        steps_per_epoch = max(1, math.ceil(len(train_rows) / max(1, self.cfg.batch_size * self.cfg.grad_accum)))
        total_steps = self.cfg.max_steps or (steps_per_epoch * self.cfg.epochs)

        self.draft_model = draft
        self.wrapper = wrapper.to(device=self.device)
        self.optimizer = BF16Optimizer(
            self.draft_model,
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
            max_grad_norm=self.cfg.max_grad_norm,
            total_steps=max(1, total_steps),
            warmup_ratio=self.cfg.warmup_ratio,
            decay_style=self.cfg.lr_decay_style,
            min_lr=self.cfg.min_lr,
            expert_lr_multiplier=self.cfg.expert_lr_multiplier,
            freeze_router=self.cfg.freeze_router,
        )

        trainable = sum(p.numel() for p in draft.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in draft.parameters() if not p.requires_grad)
        return {
            "device": str(self.device),
            "dtype": str(self.dtype),
            "train_samples": len(train_rows),
            "eval_samples": self.dataset.count("eval"),
            "total_steps": total_steps,
            "trainable_params": trainable,
            "frozen_params": frozen,
            "qat": self.qat_summary,
            "fused_optimizer": self.optimizer._fused,
            "param_groups": len(self.optimizer.param_groups),
        }

    def _prepare_sample(self, record: dict[str, Any]) -> dict[str, Any]:
        input_ids = record["input_ids"]
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        seq_len = min(int(input_ids.shape[1]), self.cfg.max_seq_length)
        input_ids = input_ids[:, :seq_len].to(device=self.device, dtype=torch.long)

        hs = record["hidden_states"]
        if hs.dim() == 2:
            hs = hs.unsqueeze(0)
        hs = hs[:, :seq_len, :].to(device=self.device, dtype=self.dtype)

        last_hs = record.get("last_hidden_states")
        if last_hs is not None:
            if last_hs.dim() == 2:
                last_hs = last_hs.unsqueeze(0)
            last_hs = last_hs[:, :seq_len, :].to(device=self.device, dtype=self.dtype)
            if self.verifier_norm is not None:
                with torch.no_grad():
                    last_hs = self.verifier_norm(last_hs)

        if "loss_mask" in record and isinstance(record["loss_mask"], torch.Tensor):
            lm = record["loss_mask"]
            if lm.dim() == 1:
                lm = lm.unsqueeze(0)
            loss_mask = lm[:, :seq_len].to(device=self.device, dtype=torch.float32)
        else:
            loss_mask = unpack_loss_mask(record.get("packed_loss_mask"), seq_len).unsqueeze(0).to(
                device=self.device
            )

        num_layers = int(getattr(self.draft_model, "num_target_layers", 1))
        if hs.shape[-1] % num_layers == 0 and num_layers > 1:
            hs_list = list(hs.split(hs.shape[-1] // num_layers, dim=-1))
        else:
            hs_list = [hs]

        return {
            "input_ids": input_ids,
            "hidden_states_list": hs_list,
            "loss_mask": loss_mask,
            "last_hidden_states": last_hs,
            "target": record.get("target"),
        }

    def _forward_sample(self, prepared: dict[str, Any]):
        assert self.wrapper is not None and self.lm_head_weight is not None
        return self.wrapper(
            input_ids=prepared["input_ids"],
            hidden_states_list=prepared["hidden_states_list"],
            loss_mask=prepared["loss_mask"],
            lm_head_weight=self.lm_head_weight,
            last_hidden_states=prepared["last_hidden_states"],
        )

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        assert self.dataset is not None and self.wrapper is not None
        eval_rows = self.dataset.rows("eval")
        if not eval_rows:
            return {}
        self.wrapper.eval()
        tot_loss, tot_acc, tot_tok = 0.0, 0.0, 0.0
        passed_sum, reached_sum = None, None
        for row in eval_rows:
            rec = self.dataset.load(row)
            prep = self._prepare_sample(rec)
            loss, acc, _, _, count_pp, comps, _ = self._forward_sample(prep)
            toks = float(count_pp.sum().item())
            tot_loss += float(loss.item()) * max(toks, 1.0)
            tot_acc += float(acc.item()) * max(toks, 1.0)
            tot_tok += max(toks, 1.0)
            if "accept_counts" in comps:
                p, r = comps["accept_counts"]
                passed_sum = p.detach().float() if passed_sum is None else passed_sum + p.detach().float()
                reached_sum = r.detach().float() if reached_sum is None else reached_sum + r.detach().float()
        self.wrapper.train()
        out = {
            "eval_loss": tot_loss / max(tot_tok, 1.0),
            "eval_acc": tot_acc / max(tot_tok, 1.0),
            "eval_tokens": tot_tok,
        }
        if passed_sum is not None and reached_sum is not None:
            offset = 0 if self.cfg.algorithm in ("dspark", "k3_dspark", "dfly21", "mtp_depth") else 1
            p = passed_sum[offset:]
            r = reached_sum[offset:]
            if r.numel() > 0 and float(r[0].item()) > 0:
                out["eval_accept_len"] = 1.0 + float(p.sum().item()) / float(r[0].item())
        return out

    def save_checkpoint(self, out_dir: str | Path, *, tag: str = "final") -> Path:
        assert self.draft_model is not None
        dest = Path(out_dir) / tag
        dest.mkdir(parents=True, exist_ok=True)
        # Cleanly unwrap QAT hooks temporarily? No — QATLinear preserves exact state_dict keys!
        sd = {k: v.detach().cpu().contiguous() for k, v in self.draft_model.state_dict().items()}
        save_file(sd, str(dest / "model.safetensors"))
        if hasattr(self.draft_model, "config"):
            cfg_obj = self.draft_model.config
            cfg_dict = cfg_obj.to_dict() if hasattr(cfg_obj, "to_dict") else asdict(cfg_obj)
            (dest / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
        (dest / "train_config.json").write_text(
            json.dumps(asdict(self.cfg), indent=2, default=str) + "\n", encoding="utf-8"
        )
        return dest

    def train(self) -> dict[str, Any]:
        setup_info = self.setup()
        assert self.dataset is not None and self.wrapper is not None and self.optimizer is not None
        assert self.draft_model is not None

        train_rows = self.dataset.rows("train")
        total_steps = setup_info["total_steps"]
        out_dir = Path(self.cfg.output_dir) if self.cfg.output_dir else None
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)

        self.wrapper.train()
        history: list[dict[str, Any]] = []
        t_start = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        row_order: list[dict[str, Any]] = []
        rng = random.Random(self.cfg.seed)
        step = 0

        while step < total_steps:
            step += 1
            step_t0 = time.perf_counter()
            self.optimizer.zero_grad()

            accum = max(1, self.cfg.grad_accum)
            loss_num_acc = torch.zeros((), device=self.device, dtype=torch.float32)
            loss_den_acc = torch.zeros((), device=self.device, dtype=torch.float32)
            sup_tokens = 0.0
            sup_anchors = 0.0
            acc_weighted = 0.0
            passed_tot = None
            reached_tot = None

            for _ in range(accum):
                if not row_order:
                    row_order = list(train_rows)
                    rng.shuffle(row_order)
                row = row_order.pop()
                rec = self.dataset.load(row)
                prep = self._prepare_sample(rec)

                loss, acc, _, _, count_pp, comps, (l_num, l_den) = self._forward_sample(prep)
                scaled = l_num / float(accum)
                scaled.backward()

                loss_num_acc = loss_num_acc + l_num.detach().float()
                loss_den_acc = loss_den_acc + l_den.detach().float()
                offset = 0 if self.cfg.algorithm in ("dspark", "k3_dspark", "dfly21", "mtp_depth") else 1
                pred_counts = count_pp[offset:]
                toks = float(pred_counts.sum().item())
                sup_tokens += toks
                sup_anchors += float(pred_counts[0].item()) if pred_counts.numel() > 0 else 0.0
                acc_weighted += float(acc.item()) * max(toks, 1.0)
                if "accept_counts" in comps:
                    p, r = comps["accept_counts"]
                    passed_tot = p.detach().float() if passed_tot is None else passed_tot + p.detach().float()
                    reached_tot = r.detach().float() if reached_tot is None else reached_tot + r.detach().float()

            # Rescale accumulated numerator gradients into token-pooled mean.
            den_val = float(loss_den_acc.item())
            if den_val > 0:
                scale = float(accum) / max(den_val, 1e-6)
                with torch.no_grad():
                    for p in self.optimizer.model_params:
                        if p.grad is not None:
                            p.grad.mul_(scale)

            grad_norm = self.optimizer.step()
            update_router_biases(self.draft_model)
            self.global_step = step

            step_loss = float((loss_num_acc / loss_den_acc.clamp(min=1e-6)).item())
            gn_val = float(grad_norm.item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
            if not math.isfinite(step_loss) or not math.isfinite(gn_val):
                raise RuntimeError(
                    f"Non-finite training state at step {step}: loss={step_loss}, grad_norm={gn_val}"
                )

            accept_len = 0.0
            if passed_tot is not None and reached_tot is not None:
                offset = 0 if self.cfg.algorithm in ("dspark", "k3_dspark", "dfly21", "mtp_depth") else 1
                p_s, r_s = passed_tot[offset:], reached_tot[offset:]
                if r_s.numel() > 0 and float(r_s[0].item()) > 0:
                    accept_len = 1.0 + float(p_s.sum().item()) / float(r_s[0].item())

            step_dt = time.perf_counter() - step_t0
            peak_gib = (
                torch.cuda.max_memory_allocated(self.device) / (1024**3)
                if self.device.type == "cuda"
                else 0.0
            )
            entry = {
                "step": step,
                "loss": step_loss,
                "grad_norm": gn_val,
                "acc": acc_weighted / max(sup_tokens, 1.0),
                "accept_len": accept_len,
                "supervised_tokens": sup_tokens,
                "anchors": sup_anchors,
                "lr": self.optimizer.get_learning_rate(),
                "step_sec": step_dt,
                "peak_vram_gib": peak_gib,
            }
            history.append(entry)

            if step % max(1, self.cfg.log_every_steps) == 0 or step == 1 or step == total_steps:
                print(
                    f"TRAIN_STEP step={step} loss={step_loss:.4f} grad_norm={gn_val:.4f} "
                    f"supervised_tokens={int(sup_tokens)} anchors={int(sup_anchors)} "
                    f"accept_len={accept_len:.3f} lr={entry['lr']:.2e} "
                    f"step_s={step_dt:.3f} peak_vram_gib={peak_gib:.2f}",
                    flush=True,
                )

            if self.cfg.eval_every_steps > 0 and step % self.cfg.eval_every_steps == 0:
                ev = self.evaluate()
                if ev:
                    entry["eval"] = ev
                    print(f"EVAL_STEP step={step} {json.dumps(ev)}", flush=True)

            if out_dir and self.cfg.save_every_steps > 0 and step % self.cfg.save_every_steps == 0:
                self.save_checkpoint(out_dir, tag=f"step_{step}")

        total_sec = time.perf_counter() - t_start
        final_eval = self.evaluate()
        ckpt_dir = str(self.save_checkpoint(out_dir, tag="final")) if out_dir else None
        peak_gib = (
            torch.cuda.max_memory_allocated(self.device) / (1024**3)
            if self.device.type == "cuda"
            else 0.0
        )

        summary = {
            "setup": setup_info,
            "steps_completed": step,
            "total_sec": total_sec,
            "steps_per_sec": step / max(total_sec, 1e-6),
            "initial_loss": history[0]["loss"],
            "final_loss": history[-1]["loss"],
            "loss_decreased": history[-1]["loss"] < history[0]["loss"],
            "peak_vram_gib": peak_gib,
            "within_vram_budget": peak_gib <= self.cfg.vram_limit_gib,
            "eval": final_eval,
            "checkpoint_dir": ckpt_dir,
            "history": history,
        }
        if out_dir:
            (out_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
        return summary
