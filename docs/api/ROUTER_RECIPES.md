# Router recipes — pointing existing tools at VegaJet

VegaJet serves an OpenAI-compatible chat route at `POST /v1/chat/completions`
and an Anthropic Messages route at `POST /v1/messages`. Any client that speaks
one of those can use it with no glue code. The model id is whatever
`GET /v1/models` reports (`vegajet` by default).

```
VEGAJET_URL=http://127.0.0.1:8080
```

Ready-to-use files live in [`recipes/`](recipes/), one copy-paste config per
tool: LiteLLM, OpenWebUI, Continue, Aider, the OpenAI and Anthropic Python
SDKs, and a curl script. All assume the server below.

Start the server first:

```bash
./build/vegajet serve model.GGUF --host 127.0.0.1 --port 8080
curl -s "$VEGAJET_URL/health"
curl -s "$VEGAJET_URL/v1/models"
```

The API key value is arbitrary: a local server accepts and ignores
`Authorization: Bearer ...`. Use `dummy` unless an authenticating proxy is in
front of it.

## 1. LiteLLM

LiteLLM gives one OpenAI-compatible gateway in front of VegaJet, so tools that
already speak LiteLLM keep working. The config is
[`recipes/litellm.config.yaml`](recipes/litellm.config.yaml):

```bash
litellm --config docs/api/recipes/litellm.config.yaml --port 4000
curl -s http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vegajet","messages":[{"role":"user","content":"Say hi"}],"temperature":0,"max_tokens":16}'
```

`drop_params: true` matters: LiteLLM otherwise forwards provider-specific
fields that VegaJet does not implement. VegaJet ignores unknown fields, but
dropping them keeps the request log clean. Streaming works; `stream_options`
with `include_usage` is supported.

## 2. OpenWebUI

OpenWebUI reads the standard OpenAI environment variables. Copy
[`recipes/openwebui.env`](recipes/openwebui.env) or use
[`recipes/openwebui.compose.yaml`](recipes/openwebui.compose.yaml). On Linux,
host networking is the least surprising way to reach a server bound to
loopback:

```bash
docker run --rm --network=host --env-file docs/api/recipes/openwebui.env \
  -v open-webui:/app/backend/data \
  ghcr.io/open-webui/open-webui:main
```

Then in the admin UI: **Settings → Connections → OpenAI API** and confirm the
base URL. The model appears as `vegajet`. If VegaJet runs on another host,
replace `127.0.0.1` with that address and bind `vegajet serve` to `0.0.0.0`
only on a trusted network.

Smoke test without the UI:

```bash
curl -s http://127.0.0.1:8080/v1/models | python3 -m json.tool
```

## 3. Continue

Continue's `config.yaml` (in the Continue config directory, not the repository)
is [`recipes/continue.config.yaml`](recipes/continue.config.yaml):

```yaml
models:
  - name: VegaJet
    provider: openai
    model: vegajet
    apiBase: http://127.0.0.1:8080/v1
    apiKey: dummy
```

The older JSON form is
[`recipes/continue.config.json`](recipes/continue.config.json), equivalent in
every field:

```json
{
  "models": [
    {
      "title": "VegaJet",
      "provider": "openai",
      "model": "vegajet",
      "apiBase": "http://127.0.0.1:8080/v1",
      "apiKey": "dummy"
    }
  ]
}
```

Continue sends `stream: true` for chat. VegaJet streams `chat.completion.chunk`
frames and terminates with `data: [DONE]`.

## 4. Aider

[`recipes/aider.env`](recipes/aider.env) sets the endpoint and model id:

```bash
set -a; . docs/api/recipes/aider.env; set +a
aider --model openai/vegajet --openai-api-base "$OPENAI_API_BASE"
```

The `openai/` prefix means "OpenAI-compatible endpoint"; the name after the
slash is what `GET /v1/models` reports. VegaJet serves no embeddings route, so
Aider builds its repo map without embeddings.

## 5. Anthropic-shaped clients

Tools that speak the Anthropic Messages API can use `/v1/messages` directly.
The base URL is the server root, without `/v1`, because the SDK appends
`/v1/messages` itself:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=dummy
export ANTHROPIC_MODEL=vegajet
```

The shim translates text, tool use and tool results; image and document blocks
return 400. Streaming uses the Anthropic event sequence (`message_start`,
`content_block_delta`, `message_delta`, `message_stop`).
[`recipes/anthropic_sdk.py`](recipes/anthropic_sdk.py) is a minimal `anthropic`
SDK program; it reads `VEGAJET_BASE_URL` and `VEGAJET_MODEL`.

## 6. OpenAI SDK and curl

[`recipes/openai_sdk.py`](recipes/openai_sdk.py) does one blocking
`chat.completions.create` and one streaming call, reading `VEGAJET_BASE_URL`,
`VEGAJET_MODEL` and `OPENAI_API_KEY`:

```bash
pip install openai
python3 docs/api/recipes/openai_sdk.py
```

[`recipes/curl.sh`](recipes/curl.sh) hits `/health`, `/v1/models`, chat
(non-streaming and SSE with usage) and `/v1/messages`; the CPU test replays its
bodies byte-for-byte against the mock:

```bash
VEGAJET_URL=http://127.0.0.1:8080 bash docs/api/recipes/curl.sh
```

## 7. Using the MIT Python client

```python
import sys
sys.path.insert(0, "clients/python")
from vegajet_client import Client

client = Client("http://127.0.0.1:8080", model="vegajet")
print(client.chat_text("Explain KV cache eviction in one sentence.", max_tokens=64))
for piece in client.stream_text("Count from one to five.", max_tokens=32):
    print(piece, end="", flush=True)
```

`Client.completions(prompt)` is a text-in/text-out shim over the chat route;
`POST /v1/completions` is not implemented by this server version.

## Smoke status

`tests/python/test_router_recipes.py` (ctest target `router_recipes_cpu`) runs
on CPU CI: it parses every config in `recipes/`, asserts the base URLs, routes
and model ids against `docs/api/openapi.yaml` and the `clients/python`
defaults, and replays all five curl requests against
`tests/mock_v1_server.py`. The OpenAI and Anthropic SDK scripts run against the
same mock when those packages are importable and skip with a visible message
otherwise; the YAML parse alone is skipped when PyYAML is absent. This
validates request and response shape, not model quality.

End-to-end smoke through LiteLLM and a real model is
[`ops/rig_jobs/VJ-221.sh`](../../ops/rig_jobs/VJ-221.sh) on a 1-card rig (pass
criterion in the file header); it is not claimed as measured here.
