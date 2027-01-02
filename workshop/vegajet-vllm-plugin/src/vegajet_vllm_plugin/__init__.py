# SPDX-License-Identifier: AGPL-3.0-only
"""VegaJet gfx906 routed-MoE K-quant plugin for pinned ttdxq/gfx906-vllm."""
from __future__ import annotations

from .config import PINNED_HOST_COMMIT, PINNED_HOST_WHEEL_PREFIX, read_config
from .dispatch import get_status, install_gguf_moe_wrapper, reset_for_testing
from .native import cpu_moe_oracle, load_manifest, verify_hsaco_integrity

__version__ = "0.1.0"
__all__ = [
    "PINNED_HOST_COMMIT",
    "PINNED_HOST_WHEEL_PREFIX",
    "__version__",
    "cpu_moe_oracle",
    "get_status",
    "install_gguf_moe_wrapper",
    "load_manifest",
    "read_config",
    "register",
    "reset_for_testing",
    "verify_hsaco_integrity",
]


def register() -> None:
    """Entry point invoked by vLLM via `vllm.general_plugins` in every worker."""
    install_gguf_moe_wrapper()
