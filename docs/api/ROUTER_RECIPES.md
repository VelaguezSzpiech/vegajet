# Router recipes — pointing existing tools at VegaJet

VegaJet serves an OpenAI-compatible chat route at `POST /v1/chat/completions`
and an Anthropic Messages route at `POST /v1/messages`. Any client that speaks
one of those can use it with no glue code. The model id is whatever
`GET /v1/models` reports (`vegajet` by default).

```
VEGAJET_URL=http://127.0.0.1:8080
```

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
already speak LiteLLM keep working.

`litellm-config.yaml`:

```yaml
model_list:
  - model_name: vegajet
    litellm_params:
      model: openai/vegajet
      api_base: http://127.0.0.1:8080/v1
      api_key: dummy
      drop_params: true
```

```bash
litellm --config litellm-config.yaml --port 4000
curl -s http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vegajet","messages":[{"role":"user","content":"Say hi"}],"temperature":0,"max_tokens":16}'
```

`drop_params: true` matters: LiteLLM otherwise forwards provider-specific
fields that VegaJet does not implement. VegaJet ignores unknown fields, but
dropping them keeps the request log clean. Streaming works; `stream_options`
with `include_usage` is supported.

## 2. OpenWebUI

OpenWebUI reads the standard OpenAI environment variables. On Linux, host
networking is the least surprising way to reach a server bound to loopback:

```bash
docker run --rm --network=host \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
  -e OPENAI_API_KEY=dummy \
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

Continue's `config.yaml` (in the Continue config directory, not the repository):

```yaml
name: vegajet
version: 1.0.0
schema: v1
models:
  - name: VegaJet
    provider: openai
    model: vegajet
    apiBase: http://127.0.0.1:8080/v1
    apiKey: dummy
    roles:
      - chat
      - edit
      - apply
```

The older JSON form is equivalent:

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

## Anthropic-shaped clients

Tools that speak the Anthropic Messages API can use `/v1/messages` directly:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=dummy
export ANTHROPIC_MODEL=vegajet
```

The shim translates text, tool use and tool results; image and document blocks
return 400. Streaming uses the Anthropic event sequence (`message_start`,
`content_block_delta`, `message_delta`, `message_stop`).

## Using the MIT Python client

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

The three recipes above are configuration documents checked in CPU CI for
shape (base URL, route, model id). End-to-end smoke through LiteLLM,
OpenWebUI and Continue needs a running endpoint and is part of the VJ-221
acceptance run on a 1-card rig; it is not claimed here as already measured.
