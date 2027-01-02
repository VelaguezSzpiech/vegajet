"""Straight-Through Estimator (STE) Quantization-Aware Training for VegaJet draft models.

Implements exact forward-pass fake quantization matching VegaJet's deployed draft weight
formats, with straight-through gradients back to BF16/FP32 master weights:

  - ``none``          : No fake quantization (pure BF16 training).
  - ``q8_0``          : ggml Q8_0 (32-col blocks, FP16 scale = max(|b|)/127, symmetric int8 [-127, 127]),
                        bit-matching ``hy41_dfly_q8.py`` for Hy4.1 DFly2.1.
  - ``fp8_e4m3_e8m0`` : DeepSeek 32x32 tile FP8 E4M3 with UE8M0 power-of-2 scales (uses TorchSpec's
                        exact ``encode_mx`` / ``decode_mx(..., "deepseek_fp8")``), matching DS4.1
                        ``VEGAJET_DSPARK_DRAFT_OVERLAY``.
  - ``mxfp8``         : OCP MXFP8 (1x32 E4M3 + UE8M0 scales via ``mx.py``).
  - ``mxfp4``         : OCP MXFP4 (1x32 E2M1 + UE8M0 scales via ``mx.py``).
  - ``w4_g32``        : Symmetric 4-bit [-7, 7] per 32-col group with FP16 scale (VegaJet W4 pack).
  - ``vj_q2_dot8``    : Symmetric 2-bit / 5-level {-2,-1,0,1,2} per 32-col group with FP16 scale
                        matching Stage-3 DSpark Q2 experts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Tuple

import torch
import torch.nn as nn

from torchspec.models.draft.moe import ExpertBank
from torchspec.models.ops.mx import decode_mx, encode_mx

SUPPORTED_QAT_SCHEMES = (
    "none",
    "q8_0",
    "fp8_e4m3_e8m0",
    "mxfp8",
    "mxfp4",
    "w4_g32",
    "vj_q2_dot8",
)

# Weights that VegaJet keeps in BF16 (matching hy41_dfly_q8.py & ds41_dspark_draft_overlay.hpp).
DEFAULT_KEEP_BF16_SUFFIXES = (
    "confidence_head.proj.weight",
    "logit_correction.out_proj.weight",
    "embed_tokens.weight",
    "lm_head.weight",
    "gate.weight",
)


@dataclass(frozen=True)
class QATConfig:
    scheme: str = "none"
    expert_scheme: str | None = None
    group_size: int = 32
    keep_bf16_suffixes: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_KEEP_BF16_SUFFIXES)

    def __post_init__(self) -> None:
        if self.scheme not in SUPPORTED_QAT_SCHEMES:
            raise ValueError(
                f"Unsupported QAT scheme {self.scheme!r}; expected one of {SUPPORTED_QAT_SCHEMES}"
            )
        if self.expert_scheme is not None and self.expert_scheme not in SUPPORTED_QAT_SCHEMES:
            raise ValueError(
                f"Unsupported expert QAT scheme {self.expert_scheme!r}; "
                f"expected one of {SUPPORTED_QAT_SCHEMES}"
            )
        if self.group_size <= 0 or (self.group_size & (self.group_size - 1)) != 0:
            raise ValueError(f"group_size must be a power of two, got {self.group_size}")

    @property
    def enabled(self) -> bool:
        return self.scheme != "none" or (
            self.expert_scheme is not None and self.expert_scheme != "none"
        )


def _quant_dequant_group_symmetric(
    w: torch.Tensor, *, group_size: int, qmax: int
) -> torch.Tensor:
    """Blockwise symmetric quantization with FP16 scale matching ggml Q8_0 / W4 / Q2."""
    orig_shape = w.shape
    cols = orig_shape[-1]
    if cols % group_size != 0:
        # Non-divisible trailing dim (e.g. small projections): keep unquantized.
        return w.to(torch.float32)
    x = w.to(torch.float32).reshape(-1, group_size)
    # Match hy41_dfly_q8.py: FP16 scale = (max(|b|) / qmax).to(fp16), then round-to-nearest.
    scale_fp16 = (x.abs().amax(dim=-1, keepdim=True) / float(qmax)).to(torch.float16)
    scale = scale_fp16.to(torch.float32)
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.where(scale == 0, torch.zeros_like(x), torch.round(x / safe_scale))
    q = q.clamp(-qmax, qmax)
    return (q * scale).reshape(orig_shape)


@torch.no_grad()
def quantize_dequantize_weight(
    w: torch.Tensor, scheme: str, *, group_size: int = 32
) -> torch.Tensor:
    """Pure no-grad quantize+dequantize of a [..., out, in] weight tensor."""
    if scheme == "none" or w.ndim < 2:
        return w
    if scheme == "q8_0":
        return _quant_dequant_group_symmetric(w, group_size=group_size, qmax=127).to(w.dtype)
    if scheme == "w4_g32":
        return _quant_dequant_group_symmetric(w, group_size=group_size, qmax=7).to(w.dtype)
    if scheme == "vj_q2_dot8":
        return _quant_dequant_group_symmetric(w, group_size=group_size, qmax=2).to(w.dtype)
    if scheme in ("fp8_e4m3_e8m0", "mxfp8", "mxfp4"):
        mx_fmt = "deepseek_fp8" if scheme == "fp8_e4m3_e8m0" else scheme
        # mx.py requires non-partial formats to divide block_cols (32).
        if mx_fmt != "deepseek_fp8" and w.shape[-1] % 32 != 0:
            return w
        codes, scales = encode_mx(w.to(torch.float32), mx_fmt, scale_policy="ceil_pow2")
        return decode_mx(codes, scales, mx_fmt).to(w.dtype)
    raise ValueError(f"Unsupported QAT scheme: {scheme!r}")


def fake_quant_weight(w: torch.Tensor, scheme: str, *, group_size: int = 32) -> torch.Tensor:
    """STE fake quantization: quantized value in forward, identity gradient in backward."""
    if scheme == "none" or w.ndim < 2:
        return w
    wq = quantize_dequantize_weight(w.detach(), scheme, group_size=group_size)
    return w + (wq - w).detach()


class QATLinear(nn.Module):
    """Drop-in STE QAT wrapper around an existing ``nn.Linear`` preserving exact state_dict keys."""

    def __init__(self, linear: nn.Linear, scheme: str, *, group_size: int = 32):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.qat_scheme = scheme
        self.qat_group_size = group_size
        self.qat_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (
            fake_quant_weight(self.weight, self.qat_scheme, group_size=self.qat_group_size)
            if self.qat_enabled
            else self.weight
        )
        return nn.functional.linear(x, w, self.bias)

    def unwrap(self) -> nn.Linear:
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        lin.weight = self.weight
        if self.bias is not None:
            lin.bias = self.bias
        return lin


class _ExpertBankQATContext:
    """Monkey-patches ExpertBank.forward cleanly with STE fake-quant on expert weights."""

    def __init__(self, bank: ExpertBank, scheme: str, group_size: int):
        self.bank = bank
        self.scheme = scheme
        self.group_size = group_size
        self._orig_forward = bank.forward

    def install(self) -> None:
        bank = self.bank
        scheme = self.scheme
        gs = self.group_size
        orig_forward = self._orig_forward

        def qat_forward(x, idx, weights, counts):
            saved = {}
            try:
                for name in bank.weight_names:
                    param = getattr(bank, name)
                    saved[name] = param
                    fq = fake_quant_weight(param, scheme, group_size=gs)
                    # Temporarily shadow attribute in __dict__ so getattr returns STE tensor
                    # without mutating nn.Parameter registration.
                    bank._parameters[name] = fq  # type: ignore[assignment]
                return orig_forward(x, idx, weights, counts)
            finally:
                for name, param in saved.items():
                    bank._parameters[name] = param

        bank._qat_orig_forward = orig_forward
        bank.forward = qat_forward  # type: ignore[method-assign]


def _should_keep_bf16(full_name: str, suffixes: Iterable[str]) -> bool:
    weight_name = f"{full_name}.weight"
    return any(weight_name.endswith(sfx) or full_name.endswith(sfx) for sfx in suffixes)


def apply_qat_hooks(model: nn.Module, config: QATConfig) -> dict[str, int]:
    """Wrap eligible ``nn.Linear`` and ``ExpertBank`` modules in-place with STE QAT.

    Preserves exact ``state_dict()`` keys so checkpoints and serving exporters see
    identical parameter names.
    """
    counts = {"linear_wrapped": 0, "expert_banks_wrapped": 0, "skipped_bf16": 0}
    if not config.enabled:
        return counts

    # Replace eligible nn.Linear modules on their parent container.
    if config.scheme != "none":
        for parent_name, parent in list(model.named_modules()):
            for child_name, child in list(parent.named_children()):
                if not isinstance(child, nn.Linear) or isinstance(child, QATLinear):
                    continue
                full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                if _should_keep_bf16(full_name, config.keep_bf16_suffixes):
                    counts["skipped_bf16"] += 1
                    continue
                if child.weight.shape[-1] % config.group_size != 0 and config.scheme in (
                    "q8_0",
                    "w4_g32",
                    "vj_q2_dot8",
                    "mxfp8",
                    "mxfp4",
                ):
                    counts["skipped_bf16"] += 1
                    continue
                setattr(
                    parent,
                    child_name,
                    QATLinear(child, config.scheme, group_size=config.group_size),
                )
                counts["linear_wrapped"] += 1

    exp_scheme = config.expert_scheme or config.scheme
    if exp_scheme != "none":
        for _, module in model.named_modules():
            if isinstance(module, ExpertBank) and not hasattr(module, "_qat_orig_forward"):
                _ExpertBankQATContext(module, exp_scheme, config.group_size).install()
                counts["expert_banks_wrapped"] += 1

    return counts


def remove_qat_hooks(model: nn.Module) -> None:
    """Restore plain ``nn.Linear`` and original ``ExpertBank.forward`` in-place."""
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, QATLinear):
                setattr(parent, child_name, child.unwrap())
    for module in model.modules():
        if isinstance(module, ExpertBank) and hasattr(module, "_qat_orig_forward"):
            module.forward = module._qat_orig_forward  # type: ignore[method-assign]
            delattr(module, "_qat_orig_forward")
