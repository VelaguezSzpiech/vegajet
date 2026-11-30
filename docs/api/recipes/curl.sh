#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Raw curl smoke for the three VegaJet routes used by the recipes.
#   VEGAJET_URL=http://127.0.0.1:8080 bash docs/api/recipes/curl.sh
# Every request below is also replayed by tests/python/test_router_recipes.py
# against the in-process mock, so the bodies stay honest.
set -euo pipefail
: "${VEGAJET_URL:=http://127.0.0.1:8080}"

# 1. Liveness + model discovery
curl -sS "$VEGAJET_URL/health"
curl -sS "$VEGAJET_URL/v1/models"

# 2. OpenAI-compatible chat (non-streaming)
curl -sS "$VEGAJET_URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"vegajet","messages":[{"role":"user","content":"Say hi in one word."}],"temperature":0,"max_tokens":16}'

# 3. OpenAI-compatible chat (SSE, usage on the final chunk)
curl -sS -N "$VEGAJET_URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"vegajet","messages":[{"role":"user","content":"Count one to five."}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":32}'

# 4. Anthropic Messages shim
curl -sS "$VEGAJET_URL/v1/messages" -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d '{"model":"vegajet","max_tokens":16,"messages":[{"role":"user","content":"Say hi in one word."}]}'
