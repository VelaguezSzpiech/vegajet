# W45A — Decouple DS4.1 fast prefill from DS4.1 fast decode verify

## Root cause / audit
- `core/fast_prefill_engine.cpp` only resolves the 17-kernel prefill suite and its descriptor arena; it does not
  touch verify selection or set `hy4_*` flags.
- The hijack came from `core/vm_engine.cpp::setup_replica`:
  1. The DS4.1 verify setup block reused the hybrid batch arena/fallback machinery and set
     `s.hy4_hybrid = true; s.hy4_verify = true;` (emitting the misleading
     `VJ_HY4_BATCH ... verify=1` log for DS4.1 and Ling verify).
  2. With `VJ_DS41_FAST_PREFILL=1` + `VEGAJET_DS41_VERIFY=6`, the shared arena width `s.batch_M` became
     `max(prefill M<=8, verify M<=6) = 8`.
  3. The DS4.1 verify probe/selection loop still passed `s.batch_M` (8) as the verify width M to
     `ds41_k7_batch_steps` / `ds41_k7_gu_step` / `ds41_k7_down_step` / dense/WoA/head probes. The separated
     verify kernels reject `M > 6` ("ds41 verify: k7 verify needs M = 2..6"), so setup cleared
     `s.ds41_verify` and `s.batch_eligible`, disabling the batched DS4.1 fast verify path and falling back to
     serial M=1 verification (the live 93.24 ms/step instead of the 36.07 ms fast verify path).

## Fix
- `core/vm_engine.hpp`:
  - Added `RankState::hybrid_verify_rows` (verify M=2..6 cap, independent of the shared arena width `batch_M`).
  - Added `RankState::ds41_prefill_max_M` (requested fast-prefill chunk cap, independent of shared `batch_M`).
- `core/vm_engine.cpp`:
  - DS4.1 verify no longer sets `hy4_verify`; it is selected solely by `ds41_verify`, and its setup log is
    `VEGAJET_DS41_VERIFY: ... hybrid batch arena ... (verify M=2..6, prefill=..., ...)`. The
    `VJ_HY4_BATCH ... verify=1` line is now emitted only for the actual Hy4 batch path (Ling/DS4.1 have their own).
  - DS4.1 verify probe/symbol selection/scratch sizing now use `verify_M = hybrid_verify_rows`
    (e.g. 6), while `batch_M` remains the shared arena width for fast prefill (e.g. 8/16).
  - Runtime verify draft-budget hint uses `hybrid_verify_rows` instead of `batch_M`; fast-prefill chunk width
    caps at `ds41_prefill_max_M`.
  - Batched-verify enablement and failure cleanup accept/clear `ds41_verify` and preserve/clear the new caps
    consistently, including the shared-arena fallback-failure path.
- `tests/test_ds41_prefill_safety.cpp`:
  - Added focused CPU regression `run_fast_prefill_verify_decouple_test()` (run by both
    `test_ds41_prefill_safety` and `test_ds41_fast_prefill`) constructing the synthetic DS4.1 TP=3 pack with
    `VJ_DS41_FAST_PREFILL=1` + `VEGAJET_DS41_VERIFY=6` + `VJ_DS41_FAST_VERIFY=1` +
    `VJ_DS41_VERIFY_GU_COMPACT/DENSE_V4/DOWN_V3/DOWN_V4/TEMPLATE_CACHE=1`.
  - Asserts fast prefill is armed (`ds41_prefill`, `batch_M == 8`, `ds41_prefill_max_M == 8`,
    17/17 fast kernels) and DS4.1 fast verify is selected (`ds41_verify`, `hybrid_verify_rows == 6`,
    `ds41_verify_dense == V4`, compact GU / dense_v4 / down_v4 / template-cache seed symbols loaded) with
    `hy4_verify == false` / `hy4_prefill == false` (no `VJ_HY4_BATCH verify=1` hijack).
  - Updated the existing 17-token FAST_PREFILL + VERIFY=6 parity case to actually keep `VEGAJET_DS41_VERIFY=6`
    across engine creation and assert `!hy4_verify` + `hybrid_verify_rows == 6`.
  - Made `configure_synth_env` clear the verify sub-toggle environment for deterministic synthetic tests.

## Verification (offline CPU-only, `build_w45a`, `MAKEFLAGS=-j2`)
- Build: `cmake -S . -B build_w45a -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON` and
  `cmake --build build_w45a --target test_ds41_prefill_safety test_ds41_fast_prefill test_ds41_fast_verify test_ds41_defaults -j2` → **PASS**.
- `ctest --test-dir build_w45a -R '^(test_ds41_prefill_safety|test_ds41_fast_prefill|test_ds41_fast_verify|test_ds41_defaults)$' --output-on-failure`
  → **4/4 passed**.
- `test_ds41_fast_prefill` evidence:
  - `VEGAJET_DS41_VERIFY=6 + FAST_PREFILL: 17/17 tokens bit-exact (M=16 + M=1 vs M=1)`
  - `W4 verify M=5: 6 steps probed, 6 verify-layout distinct from scalar layout`
  - `W45A decouple: fast prefill M<=8 armed; DS4.1 fast verify M=2..6 selected (GU_COMPACT/dense_v4/down_v4/template_cache), VJ_HY4_BATCH verify=1 off`
  - Setup now logs `VEGAJET_DS41_VERIFY: ... hybrid batch arena M=8 (verify M=2..6, prefill=1 M<=8, ...)` and
    `VEGAJET_DS41_VERIFY: ... batched verify M=2..6 ...`; no `VJ_HY4_BATCH ... verify=1` line is emitted.
- `test_ds41_prefill_safety` prints the same `W45A decouple` regression line and passes.
- `bash tools/privacy_audit.sh` → **PRIVACY AUDIT: PASS**.
- No GPU, `/dev/kfd`, gpuq, or live timing claims were used in this worker run.
