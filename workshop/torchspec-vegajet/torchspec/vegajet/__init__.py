"""VegaJet universal offline capture-and-replay speculative draft tuning package."""
from __future__ import annotations

from torchspec.vegajet.presets import (
    FLEET_PRESETS,
    EngineDescriptor,
    TrainingPreset,
    get_preset,
    load_fleet_registry,
)

__all__ = [
    "EngineDescriptor",
    "FLEET_PRESETS",
    "QATConfig",
    "TrainingPreset",
    "apply_qat_hooks",
    "fake_quant_weight",
    "get_preset",
    "load_fleet_registry",
    "remove_qat_hooks",
]


def __getattr__(name: str):
    if name in ("QATConfig", "apply_qat_hooks", "fake_quant_weight", "remove_qat_hooks"):
        from torchspec.vegajet import qat

        return getattr(qat, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
