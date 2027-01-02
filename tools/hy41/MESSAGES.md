# HY4.1 Messages and tool calls

The unified HY pack exposes `POST /v1/messages` and `POST /v1/chat/completions` over one generation path. The Python handler reads both HTTP formats. Spine v2's C++20 normalizers convert assistant tool history into OpenAI function calls and completed tool calls into Anthropic tool-use objects. The HY parser validates each call against the declared schema before publication. No endpoint executes tools. See [tool integrity and cache controls](TOOLS.md) for retry, reasoning history, template keys and rollback.

## Supported inputs

Messages requires the model ID, a positive integer `max_tokens` and a nonempty `messages` array. Use `hy41`, `hy41-flash` or `hy4.1-flash`. The engine is greedy. The adapter rejects nonzero temperature, `top_p` below 1, nonzero `min_p` and `top_k` outside 0 or 1. The default reasoning mode is high. Set `thinking.type` to `disabled` to request no thinking. Local `enabled` and `adaptive` select the engine's high mode. The engine cannot enforce a thinking budget. An explicit budget fails before generation.

Supply system content and user text as strings or arrays of text blocks. Supply custom tools with a name, optional description and object `input_schema`. Choices are `auto`, `none`, `any` or `tool` with a name. The choice accepts a boolean `disable_parallel_tool_use`. Up to 16 nonempty `stop_sequences` are supported. Images, documents, redacted or signed thinking, provider-managed tools, deferred loading and provider cache directives are unsupported. This route does not provide Anthropic signatures or hosted services.

A minimal request with one required tool is shown below.

```json
{
  "model": "hy41",
  "max_tokens": 512,
  "messages": [{"role": "user", "content": "Read notes.txt"}],
  "tools": [{
    "name": "read",
    "input_schema": {
      "type": "object",
      "properties": {"path": {"type": "string"}},
      "required": ["path"],
      "additionalProperties": false
    }
  }],
  "tool_choice": {"type": "tool", "name": "read", "disable_parallel_tool_use": true}
}
```

Append the complete returned `content` array as an assistant message. The next user message must begin with one `tool_result` per returned `tool_use`. Supply the exact `tool_use_id` and either string or text-block content. The template associates results by ID, including out-of-order results. A true `is_error` prefixes the text with `Error: `. All results must precede further user text. Missing, repeated or unknown IDs fail before generation. Assistant blocks must be ordered as thinking, text and then tools.

## Response and admission

The final stop reason is `end_turn`, `max_tokens`, `stop_sequence` or `tool_use`. Streaming begins with `message_start` and `ping`. The final `message_delta` contains authoritative input and output token counts. The server buffers the entire validated tool group until the engine's clean terminal status. Network delivery may still be interrupted. Clients should commit tool actions only after receiving `message_stop` and confirming the stop reason. Invalid output results in HTTP 502 or a terminal SSE error. The error code distinguishes invalid tool output from an engine error. No `message_stop` follows a failed stream.

For OpenAI chat streams, explicit `stream_options.include_usage=true` puts counts in a final chunk with empty choices. False omits counts. Omitting `stream_options` preserves the HY client's existing finish chunk with usage. Non-streaming raw and chat completions retain `timings` and optional `return_token_ids`. Rates are zero for unmeasurable zero-duration intervals. HY's prompt rate excludes reused tokens and decode rate excludes the first generated token.

The router checks actual context and one active slot at HY startup, defaults to 1048576 tokens, and reports queue delay in `X-VJ-Router-Queue-Ms`. A named long profile is required for a smaller fixed launch. The router never sends an HY template key to another engine. Disconnecting while queued abandons the request. Disconnecting during generation closes the upstream HTTP connection, which lets the adapter stop the engine request. The HY HTTP read timeout is six hours, including long silent prefill. The hardware lease, thermal controls and launcher time limits are unchanged.

## Offline verification

The unified build compiles `chat_normalize.cpp` with `core/spine/chat_format.cpp` and hashes the resulting `chat_normalize.so` plus `hy41_messages.py`. The adapter lazy-loads the library only on Messages requests. If it is unavailable in a standalone CPU fixture, that endpoint returns HTTP 503. The unified launcher's manifest check independently rejects missing or modified artifacts.

Run the following command from this directory. The test compiles a fresh library in the selected temporary directory unless `HY41_TEST_BRIDGE` points to a staged build. It starts a local HTTP server with a scripted pipe as the token source and runs the shared SSE contract against it. The tests make no model speed or quality measurements.

```bash
export HY41_TEST_TOKENIZER="$VEGAJET_HY41_PIN/tokenizer.json"
export TMPDIR="$DEV_BULK/builds/hy41/messages-cpu"
mkdir -p "$TMPDIR"
python3 -B test_messages.py -v
```
