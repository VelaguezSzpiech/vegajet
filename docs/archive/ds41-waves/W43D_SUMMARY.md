# W43D — Plug-and-play DS4.1 serve defaults, FAST_PREFILL + VERIFY coexistence, spaced-DSML SSE

## Changes
- **Zero-flag `vegajet serve` DS4.1 defaults** (`core/ds41_defaults.hpp`, `cli/serve_cmd.cpp`, `cli/serve_cmd.hpp`):
  `apply_ds41_serve_defaults()` activates the promoted lossless serving stack automatically for DS4.1 packs
  (`VEGAJET_DS41_VERIFY=6`, `VEGAJET_SPEC_CASCADE=1`, `VJ_VRAM_KERNARG=1`, promoted toggles and 32K shortlist
  auto-detection) while explicit envelope values always win. `--raw`, explicit `--spec off`, and
  `VJ_DS41_NO_DEFAULTS=1` opt out. Dry-run and startup report the active defaults.
- **FAST_PREFILL under `VEGAJET_DS41_VERIFY=6`** (`core/vm_engine.cpp`, `core/fast_prefill_engine.cpp`):
  fast prefill shares the hybrid verify batch arena instead of being disabled, uses the verify layout for
  W4 wo_a verify steps, sizes the shared row to the max of both layouts, and routes non-verify prefill chunks
  through `prefill_chunk_ds41`. Fast-prefill symbol list now matches the loaded 17-kernel DS4.1 suite.
- **Tests**:
  - `test_ds41_fast_prefill` (new target from `tests/test_ds41_prefill_safety.cpp`): 17/17 token parity
    (M=16 + M=1 vs M=1) with `VEGAJET_DS41_VERIFY=6` armed and 17/17 fast-prefill kernels; probes W4 wo_a
    verify steps to prove verify-layout addresses, distinct from the scalar fast-prefill layout.
  - `test_serve_ds41_dsml_sse` (new): spaced-DSML OpenAI streaming/non-streaming `tool_calls`, split across
    1..3-byte pieces, plus named `tool_choice` continuation.
  - Updated `test_ds41_defaults`, `test_serve_cli`, and `test_serve_ds41_pack_init` for serve-default
    activation/opt-out, CLI `--raw`/`--spec` explicitness, and zero-env dry-run reporting.
  - Added the small offline probe hook on `VmEngine` (`ds41_woa_w4_verify_probe`) for the regression test.

## Verification (offline CPU-only, `build_w43d`, `MAKEFLAGS=-j2`)
- `ctest --test-dir build_w43d -R '^(test_serve_ds41_dsml_sse|test_ds41_fast_prefill|test_ds41_defaults|test_serve_cli|test_vm_ds41_dispatch|test_serve_ds41_pack_init|test_ds41_prefill_safety|test_server_tools|test_ds41_dsml_stream_parser)$'`
  → **9/9 passed**.
- `test_ds41_fast_prefill` evidence: `VEGAJET_DS41_VERIFY=6 + FAST_PREFILL: 17/17 tokens bit-exact`
  and `W4 verify M=5: 6 steps probed, 6 verify-layout distinct from scalar layout`.
- `test_serve_ds41_pack_init` zero-env dry-run reports:
  `serve defaults: verify=6 cascade=1 vram_kernarg=1 shortlist=off` with promoted plan `shard_attn=1`.
- `bash tools/privacy_audit.sh` → **PASS**. No GPU/device access was used.
