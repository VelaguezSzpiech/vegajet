# SPDX-License-Identifier: AGPL-3.0-only
"""Minimal OpenAI Python SDK smoke test against a VegaJet endpoint.

    pip install openai
    python3 docs/api/recipes/openai_sdk.py

Environment: VEGAJET_BASE_URL (default http://127.0.0.1:8080),
VEGAJET_MODEL (default vegajet), OPENAI_API_KEY (default dummy).
"""

import os
import sys

from openai import OpenAI

base_url = os.environ.get("VEGAJET_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
if not base_url.endswith("/v1"):
    base_url += "/v1"
model = os.environ.get("VEGAJET_MODEL", "vegajet")
api_key = os.environ.get("OPENAI_API_KEY", "dummy")

client = OpenAI(base_url=base_url, api_key=api_key)

completion = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Say hi in one word."}],
    max_tokens=16,
    temperature=0,
)
text = completion.choices[0].message.content or ""
print("chat:", completion.object, "|", text)
assert completion.object == "chat.completion", completion.object
assert text, "empty completion"

pieces = []
for chunk in client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Count one to five."}],
    max_tokens=32,
    stream=True,
):
    if chunk.choices:
        pieces.append(chunk.choices[0].delta.content or "")
print("stream:", "".join(pieces))
assert pieces, "no stream deltas"

print("openai-sdk: ok")
sys.exit(0)
