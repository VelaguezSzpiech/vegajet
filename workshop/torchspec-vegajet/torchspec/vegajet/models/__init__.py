"""VegaJet draft model adapters (Hy4.1 DFly2.1, pure-PyTorch depth-K MTP, DS4.1 DSpark overlay)."""

from torchspec.vegajet.models.dfly21 import HY4DFly21Config, HY4DFly21DraftModel, HY4DFly21Model
from torchspec.vegajet.models.ds41_dspark import (
    DS41_OVERLAY_BF16_PLANES,
    DS41_OVERLAY_FP8_PROJECTIONS,
    DS41_OVERLAY_EXPECTED_PLANES,
    extract_ds41_overlay_weights,
    verify_ds41_overlay_safetensors,
)
from torchspec.vegajet.models.mtp_draft import MTPDepthConfig, MTPDepthDraftModel, MTPDepthModel

__all__ = [
    "DS41_OVERLAY_BF16_PLANES",
    "DS41_OVERLAY_EXPECTED_PLANES",
    "DS41_OVERLAY_FP8_PROJECTIONS",
    "HY4DFly21Config",
    "HY4DFly21DraftModel",
    "HY4DFly21Model",
    "MTPDepthConfig",
    "MTPDepthDraftModel",
    "MTPDepthModel",
    "extract_ds41_overlay_weights",
    "verify_ds41_overlay_safetensors",
]
