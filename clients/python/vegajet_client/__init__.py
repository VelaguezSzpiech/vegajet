# SPDX-License-Identifier: MIT
"""VegaJet OpenAI-compatible Python client (standard library only)."""

from .client import DEFAULT_BASE_URL, DEFAULT_MODEL, Client, VegaJetError, __version__

__all__ = ["Client", "VegaJetError", "DEFAULT_BASE_URL", "DEFAULT_MODEL", "__version__"]
