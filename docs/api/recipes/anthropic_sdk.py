# SPDX-License-Identifier: AGPL-3.0-only
"""Minimal Anthropic Python SDK smoke test against the VegaJet /v1/messages shim.

    pip install anthropic
    python3 docs/api/recipes/anthropic_sdk.py

Environment: VEGAJET_BASE_URL (default http://127.0.0.1:8080),
VEGAJET_MODEL (default vegajet), ANTHROPIC_API_KEY (default dummy).
The Anthropic SDK appends /v1/messages itself, so the base URL has no /v1.
"""

import os
import sys

from anthropic import Anthropic

base_url = os.environ.get("VEGAJET_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
if base_url.endswith("/v1"):
    base_url = base_url[: -len("/v1")]
model = os.environ.get("VEGAJET_MODEL", "vegajet")
api_key = os.environ.get("ANTHROPIC_API_KEY", "dummy")

client = Anthropic(base_url=base_url, api_key=api_key)

message = client.messages.create(
    model=model,
    max_tokens=16,
    messages=[{"role": "user", "content": "Say hi in one word."}],
)
text = "".join(block.text for block in message.content if block.type == "text")
print("message:", message.type, "|", message.stop_reason, "|", text)
assert message.type == "message", message.type
assert message.role == "assistant", message.role
assert text, "empty message text"

print("anthropic-sdk: ok")
sys.exit(0)
