# W33D offline handoff (partial)

## Implemented
- Shared DS4.1 bench defaults, including OLORA W4 V2 and HC pre V2, with explicit overrides and the opt-out preserved. Serve applies the same environment defaults on a DS4.1 pack manifest, but does not yet support opening that pack (below). Neither fast prefill nor verify host zero is enabled.
- Added buffered compact/spaced DSML response parsing for `calls` and `function_calls`, parallel invokes, typed parameters and byte-split streams. Existing server event serialization consumes the resulting tool-call events. CPU parser tests cover one-byte, 3-byte, full-input and pseudorandom splits.
- Existing bring-up checks `VJ_ENGRAM_HASH_TABLES`, then pack and selected source directory, with source selected from the explicit option, manifest, or nearby directories. This is not yet wired into serve's pack handling.

## Not completed / blockers
- **Zero-flag pack serve is not working**: `cli/serve_cmd.cpp` tries to read the model path as a GGUF tokenizer before engine creation. It needs a pack-aware tokenizer, DS41 bring-up, engine binding, prompt formatting and Engram wiring; setting defaults does not supply these.
- **Fast prefill parity is not fixed or established under the promoted stack.** The existing CPU safety test exercises a synthetic batched-vs-serial path, not the promoted W4/HC_MEGA/SHARD_ATTN_TP3 numerical behavior. No root cause was confirmed; the default remains off. BAR0 code was not changed.
- DSML server-specific SSE integration, malformed/oversize input hardening and end-to-end DeepSeek prompt/template coverage remain to be tested. The existing server test exercises classic tool calls, not DSML.
- No GPU, live model execution, or writes to the model mount were performed. Hardware verification remains coordinator-owned.

## Offline verification
`cmake --build --preset cpu-release --target vegajet test_ds41_defaults test_ds41_dsml_stream_parser test_tool_call_parser test_ds41_prefill_safety test_server_tools -j2` succeeded under the required compile environment. The corresponding five CTest cases passed; `tools/privacy_audit.sh` passed. The optional real-pack portion of the prefill test was not supplied.
