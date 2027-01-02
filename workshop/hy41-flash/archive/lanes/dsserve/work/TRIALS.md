# dsserve trials / evidence

## Round 1 — tokenizer reference (MEASURED)
- Reference: Hugging Face `tokenizers` 0.23.3 via `transformers` 5.24.0.dev0 AutoTokenizer on
  tencent/Hy4.1-flash `tokenizer.json` (offline, local fixture).
- Command: tokenizer test binary (under heavy/light lock) `test_hy41_tokenizer`.
- Result: **20 / 20 mixed-text cases exact token id match**, decode round trip exact. Cases include English,
  contractions, German umlauts, Chinese, Japanese/Korean, C++/Python code, emoji sequences/flags, whitespace/digits,
  Hy4 role/tool/think/reasoning-mode tags, Unicode punctuation, markdown. Malformed JSON rejected with an error.
- `hy41 tokenizer: 20 mixed-text cases match the Hugging Face tokenizer, round trip exact` (exit 0).

## Round 1 — chat template vs original Jinja (MEASURED)
- Reference: original `chat_template.jinja` executed by `transformers.TokenizerBackend.apply_chat_template`
  (Jinja2 environment trim_blocks=true, lstrip_blocks=true, HF tojson filter, messages arguments converted from
  OpenAI JSON strings to objects, as HF expects).
- Cases: 35 in `tests/fixtures/hy41/template_cases.json` (tools, multi tools, deferred/strict, tool calls with typed
  and Unicode/nested args, tool results/reorder/duplicate-id fallback/id-field, text content parts, reasoning high
  and no_think, preserved_thinking true/false, raw_last_assistant, fallback_strategy, tool_choice none hides tools,
  orphan tool result, Unicode system/user, two system messages, multi-turn reasoning).
- Command: `test_hy41_chat`.
- Result: **35 / 35 prompts byte-identical and prompt token ids identical**. Request parser errors checked
  (`reasoning_effort=low`, non-bool `chat_template_kwargs.preserved_thinking`, non-object assistant tool arguments).
- `hy41 chat template: 35 cases byte-identical to Hugging Face Jinja rendering (prompt tokens too)` (exit 0).

## Round 1/2 — chat server tests (MEASURED, PASS)
- `test_hy41_serve`: in-process `OpenAiServer` + `Hy41ServeEngine` + `FakeEngine` + real tokenizer/template fixtures.
- Result: exit 0 —
  `hy41 serve: models, stream/non-stream, reasoning high/no_think, tool calls/results, stop, cancel, usage/timings, chats, prefix cache and errors OK`.
- Covered: /v1/models; non-stream and SSE chat; high reasoning split into reasoning_content + content; no_think via
  top-level and chat_template_kwargs (prompt probe scripts); one/several tool calls; schema-typed args; 400-byte
  argument streamed as multiple SSE argument chunks; parallel_tool_calls=false; tool result history; malformed/unknown
  call fallback to content; stop string/array; cancel on client disconnect (server stats cancelled>=1, steps stopped,
  server healthy after); usage/timings/cached_tokens; 3 concurrent chats with distinct prompts; exact repeat prefix
  cache hit cached_tokens=prompt-1; direct engine save/restore byte-identical + rollback + corrupt snapshot rejected +
  prefix-tree lookup; clear 400/404/405 errors and short-context 400.
- Fixes found while testing:
  - FakeEngine marker matching by token sequence failed when marker text merged with surrounding punctuation/space;
    switched to exact text search in decoded prompt (latest marker wins).
  - `pending_think` source string was missing angle brackets (fixed to emit ` thinking`; verified by hex).
  - Test bound a reference to a subobject of a temporary `json::Value` (UB, appeared as mismatch); kept parsed JSON alive.
- CLI smoke (MEASURED, PASS): `hy41_serve --host 0.0.0.0` exits 2 with "listens on 127.0.0.1 only"; server on
  127.0.0.1:18141 answered /v1/models, non-stream chat and streaming SSE with usage in a few seconds.

## Round 1/2 — lane ref independent golden values (MEASURED, PASS)
- Lane ref files: `/srv/dev/projects/hy41-flash/ref/work/golden/golden_prompts.jsonl` (32 cases) and
  `golden_tokens.jsonl` (14 texts), produced by ref from the same three model files (same sha256).
- Command: built `hy41_serve` then
  `hy41_serve --tokenizer-json tests/fixtures/hy41/tokenizer.json --chat-template tests/fixtures/hy41/chat_template.jinja
  --check-golden-prompts ref/work/golden/golden_prompts.jsonl --check-golden-tokens ref/work/golden/golden_tokens.jsonl`
- Result: `ref golden prompts: 32 checked, 0 mismatches` and `ref golden tokens: 14 checked, 0 mismatches` (exit 0).
  Covers basic/system/no-think, no_gen_prompt, multi-turn/history reasoning, Unicode German/Chinese/mixed, code,
  content parts, empty user, tools/two tools/system/strict+defer, tool result/answered/args types/parallel reordered/
  unknown id/two rounds/content parts, preserved_thinking false, no_think history, continue last assistant, empty args,
  late system.

## Environment note
- Both `heavy.sh` and `light.sh` locks are shared by all Hy4 lanes and often have several waiters; keep builds/tests
  short and queue rather than timeout-kill (we killed waiters twice, no shared state harmed).

## Round 2 — aliases, forced tool calls, MCP CPU round trip, real-engine adapter, 200k inputs (MEASURED, PASS)
- Baseline: all commands under `light.sh`; no card runs (INBOX item 4: "No card runs").
- `test_hy41_tokenizer`: PASS, 20 mixed-text cases exact and decode round trip exact.
- `test_hy41_chat`: PASS, 35/35 prompts and token ids byte-exact; forced-tool prompt suffix checks; invalid effort
  `extreme` rejected, `preserved_thinking` non-bool rejected.
- `test_hy41_serve`: PASS. Includes effort aliases (medium/max/xhigh -> high, low/minimal/none -> no_think, unknown
  -> 400), forced `tool_choice:"required"` and named function call prefill, and a server without the Hy4 hook still
  accepts arbitrary effort strings (other models unchanged). Message:
  `hy41 serve: models, stream/non-stream, reasoning high/no_think, tool calls/results, stop, cancel, usage/timings, chats, prefix cache and errors OK`.
- `test_hy41_long_input`: PASS. MEASURED:
  - template+tokenizer: 50k words -> 50021 tokens in 34.3 ms; 200k words -> 200021 tokens in 144.8 ms (ratio 4.23,
    tokens ratio 4.00).
  - prefix cache: 17 snapshots / 50021 tokens in 0.7 ms; 17 snapshots / 200021 tokens in 2.4 ms (ratio 3.62).
  - ServeEngine prefill+cache with FakeEngine: 50000 tokens in 36.4 ms (2 saves); 200000 tokens in 150.8 ms
    (2 saves) (ratio 4.15); adaptive `max_snapshots=16` bounds snapshot count.
  - Print: `hy41 long input: template/tokenizer/prefix cache linear at 200k tokens OK`.
- `tests/test_hy41_mcp.py` against real `hy41_serve` (FakeEngine) + stdlib stdio MCP server: PASS:
  - initialize + tools/list `['add','echo','fail_tool']`;
  - one echo call streaming (13 SSE chunks), args `{"text":"hi","tag":"one"}`, result marker matched;
  - two calls in one turn (`echo`, `add`), typed integer args `a=2, b=3`, returned `Sum: 5`;
  - failing tool returns `isError` and text `intentional MCP failure`, follow-up answer still generated;
  - cancelled streaming turn (client disconnect) executes no pending tool, server stays alive/healthy, next turn works.
  Print: `MCP round trip ALL OK`.
- `test_hy41_engine_emu`: PASS. Real `Hy41KfdEngine` adapter over core CPU emulator (`tests/hy41_emu.hpp`), one layer
  (layer 0 dense+sparse cache/index), 3 cards. Row-by-row prefill (one and split calls), step, rollback byte-exact
  snapshot, save/restore cache+index+position+history byte-exact into another sequence, corrupt snapshot rejected.
  Print: `hy41 engine kfd adapter (CPU emulator, 1 layer): ... OK (18488 bytes snapshot)`.
- Normal `core/hy41_engine_kfd.cpp` compile (KFD runtime enabled) also passed syntax/object compile; KFD runtime itself
  not executed on cards (no card runs this round).

