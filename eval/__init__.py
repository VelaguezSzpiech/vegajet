# SPDX-License-Identifier: AGPL-3.0-only
"""vj-eval: KLD comparison and a deterministic six-task mini suite for VegaJet.

The package is standard-library only.  The suite talks to any
OpenAI-compatible ``/v1`` endpoint through the MIT-licensed client in
``clients/python/vegajet_client``; the client is re-exported here so a single
import path works from the repository root.
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLIENT_DIR = os.path.join(_ROOT, "clients", "python")
if _CLIENT_DIR not in sys.path:
    sys.path.insert(0, _CLIENT_DIR)

from vegajet_client import Client, VegaJetError  # noqa: E402

__all__ = ["Client", "VegaJetError"]
__version__ = "0.1.0"
