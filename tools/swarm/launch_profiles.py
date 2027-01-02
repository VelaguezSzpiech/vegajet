# SPDX-License-Identifier: AGPL-3.0-only
"""Shared launch shapes; these describe native server capacity, not host admission."""

QWEN4_PROFILES = {
    "qwen4-250k": dict(ctx=262144, chats=16, reasoning_effort="xhigh", park_gb=8),
    "qwen4-118k": dict(ctx=122880, chats=30, reasoning_effort="xhigh", park_gb=8),
}


def qwen4_matches(name, models):
    """Match the native /v1/models schema. /health exposes no context limit."""
    profile = QWEN4_PROFILES.get(name)
    if not profile or not isinstance(models, dict) or not isinstance(models.get("data"), list):
        return False
    return any(isinstance(row, dict) and row.get("id") == "qwen4-35b-a3b"
               and type(row.get("context_length")) is int and row["context_length"] == profile["ctx"]
               for row in models["data"])
