# dsserve lane notes — Hy4.1 Flash chat server

## State (round 2, after merging hy41/main)
CPU work only; no card runs (INBOX item 4 says no card runs; send-back "no card run" is covered by that rule).
Branch `hy41/dsserve`; merged `hy41/main` (core step/loader/layout/emulator + kernels) into this branch.
Model files from tencent/Hy4.1-flash (public small files only), fixtures committed under `src/tests/fixtures/hy41/`.

### What exists
- `core/hy41_tokenizer.{hpp,cpp}`: HF `tokenizer.json` -> `core/bpe_tokenizer` (120832 vocab, `hy_v4` pretokenizer,
  added special/user-defined tokens). `core/bpe_tokenizer.{hpp,cpp}` now has a byte trie for special-token matching
  (O(text length), replacing O(text * 832 added tokens)).
- `core/hy41_chat.{hpp,cpp}`: renders the model's actual `chat_template.jinja` through `core/chat_template`; supports
  tools, tool calls/results, reasoning high/no_think, preserved_thinking, raw_last_assistant, fallback_strategy.
  `normalize_reasoning_effort`: high/medium/max/xhigh -> high; low/minimal/none/no_think -> no_think; other -> error.
  Forced `tool_choice` required/named appends the Hy4 tool-call opening tags (and name for named) to the prompt.
- `core/hy41_engine.hpp`: abstract engine (`info`, `position`, `reset`, `prefill`, `step`, `rollback`, `save`, `restore`).
- `core/hy41_fake_engine.{hpp,cpp}`: scripted CPU engine (marker text in decoded prompt, latest wins, delays/counters).
  Long-prompt prefill is linear: full prompt decode only at first and final chunk, not every intermediate chunk.
- `core/hy41_prefix_cache.hpp`: exact token-prefix tree to opaque engine state bytes, LRU byte budget, `find` returns
  a snapshot strictly shorter than the new prompt.
- `core/hy41_tools.hpp`: Hy4 native tags -> pseudo-Hermes stream consumed by `core/server.cpp` StreamParser; typed
  args from tool schema; multiple calls; malformed falls back to raw content. Supports starting inside a forced call.
- `core/hy41_serve_engine.{hpp,cpp}`: prompt render/tokenize, context checks, slots, prefix restore/prefill in chunks,
  adaptive snapshot stride with `max_snapshots` (default 16, so 200k prompts do not save hundreds of snapshots),
  streaming, cancellation, usage/timing/prefix fields, reasoning high split, forced tool calls.
- `core/hy41_engine_kfd.{hpp,cpp}`: real-engine adapter behind `hy41::Engine`.
  - `StepRuntime` interface isolates inputs/build/execute/argmax/state-regions/rollback.
  - `Hy41KfdEngine`: row-by-row prefill, step, rollback, save/restore with HKF1 header (position, history,
    per-sequence cache rows, index keys, raw ring) and canonical zeroing of unused slots in an open 4-token pool tile
    so save/restore/rollback snapshots are byte-exact.
  - `KfdStepRuntime` + `make_kfd_runtime`: three-card KFD runtime using `core/kfd_device.hpp`, `core/hy41_loader.hpp`,
    `core/hy41_step.hpp` StepBuilder and embedding/Engram row reads from files (POSIX pread; card execution is untested
    here — no card runs, and the host direct-I/O/RowReader path should be checked on the real engine later).
  - Compiled behind `HY41_ENGINE_NO_KFD_RUNTIME` for the CPU emulator test so it links without KFD runtime.
- `core/server.{hpp,cpp}`: shared server moved Hy4 effort validation behind `ServerOptions::normalize_reasoning_effort`
  (unset = old permissive behavior for other models); added `ServerOptions::parser_tool_prefill` (false for Hy4 so
  forced tool calls are not prefilled a second time by the Hermes parser); parse top-level/kwargs effort and kwargs.
- `tools/hy41_serve.cpp`: CPU server binary using FakeEngine; registers Hy4 effort hook and disables parser tool
  prefill; loopback-only; `--marker-script`, delays, prefix cache chunk/stride/max-snapshots options, golden checks.
- `tools/hy41_mcp_server.py`: stdlib stdio MCP server (`initialize`, `notifications/initialized`, `tools/list`,
  `tools/call`) with `echo`, `add`, `fail_tool`.
- `tools/hy41_mcp_client.py`: stdio MCP client + OpenAI chat loop (streaming/non-streaming), converts MCP tools to
  OpenAI tools, executes calls, feeds tool results back, supports cancel on client disconnect.
- Tests: `test_hy41_tokenizer`, `test_hy41_chat`, `test_hy41_serve`, `test_hy41_long_input`,
  `test_hy41_mcp.py`, `test_hy41_engine_emu` (uses core `tests/hy41_emu.hpp` on layer 0/sparse cache with 3 cards).
- CMake: added `core/hy41_engine_kfd.cpp`, `test_hy41_long_input`, `test_hy41_engine_emu`, `test_hy41_mcp`.
- Informed lane core in `core/work/INBOX.md` about the adapter runtime hook and HKF1 snapshot layout.

### Known limitations / follow-ups
- `logprobs` still returns clear 400 (not requested this round).
- Only text content parts; image/video request parts return clear 400.
- KFD real-card path (`KfdStepRuntime`) is code/syntax checked only. Needs a CPU/real-engine pass before cards: the
  baseline core engine uses `RowReader` direct I/O; this adapter currently uses plain `pread`, and `context` should
  respect core's mirrored-context limit for now. Snapshot size on real weights at long context is large (cache/index);
  default prefix cache budget will evict them; a compact/delta prefix snapshot is future work.
- `Hy41KfdEngine::rollback` relies on cache positions beyond `keep_tokens` never being read before overwrite (true for
  kernels: attention masks positions > current pos; raw ring only reads current 4-token pool); saved sparse tiles
  canonicalize unused slots to zero. Byte-equality after rollback across >64 positions with a wrapped raw ring is not
  guaranteed by the raw-ring bytes even though continuation is; document/test if needed.
- Cache pool tile mask is currently for `pos < kMirrored` layout; striped contexts > kMirrored need review.
- Full CMake build not run this round (direct g++ build scripts in `/srv/dev-bulk/builds/hy41/dsserve/`).

### Build / test commands
All through `heavy.sh` or `light.sh`; build tree `/srv/dev-bulk/builds/hy41/dsserve/`.
Scripts there: `build_round2.sh` (core objects + tests + hy41_serve + emu), `build_fix.sh`, `build_chat.sh`,
`run_all.sh` (tokenizer/chat/serve/long/mcp/emu).

### Round 2 test results (all PASS, MEASURED, light.sh)
- tokenizer 20/20; chat 35/35 + forced suffix; serve suite incl. effort aliases/required/named/other-model pass-through.
- long input: 200k template+tokenizer 144.8 ms vs 34.3 ms at 50k (ratio 4.23); prefix cache 200k 2.4 ms vs 0.7 ms;
  ServeEngine 200k prefill+cache 150.8 ms vs 36.4 ms (ratio 4.15, 2 saves with max_snapshots=16).
- MCP test: initialize/tools/list, one call, two calls in one turn, failing tool, cancelled turn + healthy follow-up ALL OK.
- engine emu adapter: one layer, 3 cards, prefill row by row, step, rollback, save/restore cache+index+position exact,
  corrupt snapshot rejected (18488-byte snapshot). Normal KFD source compiles; no card run per INBOX item 4.
