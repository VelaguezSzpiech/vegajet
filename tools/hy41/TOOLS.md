# HY4.1 tool integrity and template replay

The Python server uses Jinja2 and the pack's own `tokenizer.json`. Requests with function declarations also need Python `jsonschema` 4.x with `Draft202012Validator`. Missing support fails the request before generation. The CPU tests used jsonschema 4.10.3. No Hugging Face Python tokenizer is needed.

## Reasoning history

The default `reasoning_history` is `template`. It preserves the vendor template's decisions. The optional native boolean `chat_template_kwargs.preserved_thinking` is available in this mode. Its false setting still retains reasoning after the last user turn.

For the T02 comparison, set `reasoning_history` to `preserve` or `strip` in a chat request. The first uses the supplied assistant history with preserved thinking enabled. The second removes both `reasoning` and `reasoning_content` from copies of all assistant messages, including the latest tool continuation. Both settings apply to the bounded retry. Combining explicit preservation with `no_think` fails before generation because the template suppresses that history. Do not mix an explicit history arm with the native boolean.

Only send history the current client is authorized to see. These controls affect the prompt. They do not disable newly generated reasoning or change native KV reuse. Set `prefix_cache` to `off` for isolated comparison and compare the reported `rendered_prompt_bytes`, prompt IDs and tool quality separately. The HTTP tests check the actual prompt hash on the local engine pipe and cancellation on a scripted response. They cannot establish GPU cache isolation.

## Tool calls

`/v1/chat/completions` accepts OpenAI function definitions, `tool_choice` values `auto`, `required`, `none` or a named function, and the boolean `parallel_tool_calls`. Use JSON Schema 2020-12 object parameters. Local JSON pointers such as `#/$defs/item` work. Absolute references, changing base URIs and dynamic references are refused. Deferred tools must be explicitly enabled by supplying the function without `defer_loading`. Use explicit types for each field. HY emits strings literally, so a field accepting strings preserves the exact text even when the value resembles a number or JSON. Set `additionalProperties: false` for closed objects. Express allowed path syntax in the schema. The executor must enforce its own directory, permission and side effect rules.

The parser accepts a single complete call cluster. Missing or extra delimiters, duplicate keys, invalid UTF-8 in arguments, nested control IDs, ambiguous literal tags, invalid schemas and violations of the requested tool choice fail closed. `Parser.feed()` emits text. Call `Parser.end(reason)` only upon terminal status and consume its tool events. An interrupted or truncated cluster never yields a call. A tool-bearing reply sends every validated call in one SSE event with `finish_reason` set to `tool_calls`. A malformed output produces HTTP 502 or an SSE error of type `invalid_tool_output`. No tool is executed by the server. The protocol cannot always recover the model's intended meaning from a syntactically valid string. This is post-generation validation. No constrained sampler or tool success rate is claimed.

The default `tool_retries` is zero. Setting it to 1 enables one bounded retry with a reminder appended as another user message. Text is buffered until success when this option is enabled. Both attempts share the requested output budget. A cancelled request, exceeded output budget or insufficient context prevents retry. The response records discarded work in `timings` and includes both attempts in `usage`. Retrying changes the prompt and belongs to the quality experiment. Use zero for exact comparisons.

## Template cache

The default `template_cache` is false. To opt in, set it to true in a chat request. For later requests in that same trust group, repeat the flag and send back the latest response header `X-VJ-Template-Key` as a request header. Protect this server-issued random bearer key like other session credentials. Avoid recording it in request logs. Missing, evicted, mismatched and unknown keys take the full tokenizer path. Caller-provided session names confer no access. Restarting the process discards every entry.

The cache keeps only the leading system block through the first complete HY end token. It compares exact rendered prefix bytes, tool definitions in order and the template identity, within one tokenizer instance. It always renders the full template. Arbitrary BPE boundaries, user messages, attention state and generated outputs are never cached by this feature. The LRU has 64 entries and a 2 MiB payload limit, plus bounded Python object overhead. Prefixes without the cut in the first 65,536 characters bypass caching. `template_tokens_reused` counts host tokenization work only. Timing fields `render_ms`, `tokenize_ms` and `queue_ms` are distinct from native KV reuse and generation. Disable the request flag for immediate rollback.

## Offline verification

Run from the source directory with the matching installed pack and existing private campaign data available. Keep outputs in the campaign's bulk build directory. The HTTP tests run the real handler with a scripted pipe fixture. These commands do not start a GPU engine.

```bash
export HY41_TEST_TOKENIZER="$VEGAJET_HY41_PIN/tokenizer.json"
python3 -B test_tool_integrity.py -v
python3 -B test_tool_replay.py --control-dir "$VEGAJET_HY41_PIN"
python3 -B test_template_replay.py --project "$DEV_PROJECTS/hy41-flash" \
    --tokenizer "$HY41_TEST_TOKENIZER" --control-dir "$VEGAJET_HY41_PIN" --blocks 15 --seed 1230
```

The replay uses the preexisting local session reader and logs only IDs of cases, digests, counts and timings. It checks every input token for one, two and four interleaved histories. Each session gets a private key. The primary metric is time spent rendering and tokenizing. The alternating brackets compare the center run against the mean of the flanking runs. Ratios above 1 favor caching. Intervals use 10,000 bootstrap resamples of whole brackets. This is a CPU microbenchmark. It cannot certify inference speed, GPU concurrency, hardware parity or solved tasks per hour.
