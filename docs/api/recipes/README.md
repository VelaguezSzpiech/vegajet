# Router recipes (VJ-221)

Copy-paste configs for pointing existing tools at `vegajet serve`. The server
speaks OpenAI-compatible chat at `POST /v1/chat/completions` and Anthropic
Messages at `POST /v1/messages`; the default model id is `vegajet` from
`GET /v1/models`.

| File | Tool | Notes |
|---|---|---|
| `litellm.config.yaml` | LiteLLM proxy | `openai/vegajet` → `http://127.0.0.1:8080/v1` |
| `openwebui.env`, `openwebui.compose.yaml` | OpenWebUI | standard `OPENAI_API_*` vars, host network |
| `continue.config.yaml`, `continue.config.json` | Continue | `provider: openai`, `apiBase` ends in `/v1` |
| `aider.env` | Aider | `--model openai/vegajet` |
| `openai_sdk.py` | OpenAI Python SDK | chat + streaming |
| `anthropic_sdk.py` | Anthropic Python SDK | `/v1/messages`, base URL without `/v1` |
| `curl.sh` | curl | every route, replayed by CI against the mock |

All of these expect a server on `http://127.0.0.1:8080`. Override with
`VEGAJET_URL` (curl/SDK scripts read `VEGAJET_BASE_URL`). The API key is
ignored by a local server; `dummy` is a placeholder for proxies that demand
one.

CPU CI (`tests/python/test_router_recipes.py`) parses every config, checks the
base URLs, routes and model ids against `docs/api/openapi.yaml`, and replays
the curl bodies against `tests/mock_v1_server.py`. The SDK scripts run when
the `openai` / `anthropic` packages are importable and are skipped otherwise.
End-to-end smoke through a real gateway is the rig job `ops/rig_jobs/VJ-221.sh`.
