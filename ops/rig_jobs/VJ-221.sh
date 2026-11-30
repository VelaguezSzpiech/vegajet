#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-221 router recipes — end-to-end LiteLLM smoke on one GPU card.
#
# Pass criterion: each queued job exits 0 and its log contains "litellm-smoke: ok"
# followed by "openai-sdk: ok" and "anthropic-sdk: ok"; the chat response carries
# non-empty assistant text from the real model.
# Preconditions: built ./build/vegajet, `litellm` CLI, curl, and the anthropic
# package importable; a model.GGUF path passed as the job argument.
tools/rig_queue.sh --cards 0 --timeout 1800 --label VJ-221 -- bash -c '
set -euo pipefail
MODEL=${1:?usage: VJ-221.sh model.GGUF}
./build/vegajet serve "$MODEL" --host 127.0.0.1 --port 8080 >/tmp/vj221-serve.log 2>&1 &
srv=$!
lit=0
trap "kill $srv 2>/dev/null || true; kill $lit 2>/dev/null || true" EXIT
for _ in $(seq 120); do
  curl -sf http://127.0.0.1:8080/health >/dev/null && break
  sleep 1
done
curl -sf http://127.0.0.1:8080/health
echo
litellm --config docs/api/recipes/litellm.config.yaml --host 127.0.0.1 --port 4000 >/tmp/vj221-litellm.log 2>&1 &
lit=$!
for _ in $(seq 120); do
  curl -sf http://127.0.0.1:4000/health/liveliness >/dev/null && break
  sleep 1
done
resp=$(curl -sS http://127.0.0.1:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"vegajet\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in one word.\"}],\"temperature\":0,\"max_tokens\":16}")
echo "$resp"
python3 -c "import json,sys; d=json.load(sys.stdin); assert d[\"choices\"][0][\"message\"][\"content\"]; print(\"litellm-smoke: ok\")" <<<"$resp"
VEGAJET_BASE_URL=http://127.0.0.1:8080 python3 docs/api/recipes/openai_sdk.py
VEGAJET_BASE_URL=http://127.0.0.1:8080 python3 docs/api/recipes/anthropic_sdk.py
' _ model.GGUF
