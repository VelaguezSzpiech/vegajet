# SPDX-License-Identifier: AGPL-3.0-only
"""Configuration and constants for vegajet-vllm-plugin."""
from __future__ import annotations

import os
from dataclasses import dataclass

PINNED_HOST_COMMIT = "2d34adc8ce420b048cbcdfc8bc2de731ec45cdf0"
PINNED_HOST_WHEEL_PREFIX = "0.26.1rc1.dev6705+g32b28fcf0f"
SUPPORTED_QUANT_TYPES = frozenset({12, 13, 14})  # Q4_K, Q5_K, Q6_K
GGML_BLOCK_BYTES = {12: 144, 13: 176, 14: 210}


@dataclass(frozen=True)
class PluginConfig:
    enabled: bool
    diag: bool
    max_tokens: int
    proof_log_path: str | None
    allow_version_mismatch: bool


def read_config() -> PluginConfig:
    raw_op = os.environ.get("VEGAJET_OP", "0").strip().lower()
    enabled = raw_op in {"1", "true", "yes", "on"}
    raw_diag = os.environ.get("VEGAJET_DIAG", "0").strip().lower()
    diag = raw_diag in {"1", "true", "yes", "on"}
    try:
        max_tokens = max(1, int(os.environ.get("VEGAJET_MAX_TOKENS", "16")))
    except ValueError:
        max_tokens = 16
    proof_log = os.environ.get("VEGAJET_PROOF_LOG") or None
    allow_mismatch = os.environ.get("VEGAJET_ALLOW_VERSION_MISMATCH", "0") == "1"
    return PluginConfig(
        enabled=enabled,
        diag=diag,
        max_tokens=max_tokens,
        proof_log_path=proof_log,
        allow_version_mismatch=allow_mismatch,
    )
