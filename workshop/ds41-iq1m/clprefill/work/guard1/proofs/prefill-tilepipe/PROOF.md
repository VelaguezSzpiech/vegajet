# TilePipe: Single-Pass Chunked-Scratch Overlapped Prefill Pipeline

## Baseline (MEASURED)
`clprefill/work/cards/real3.log` (`n=1200, tile=512`, last logits only, median of 2):
- Wall: **3,317.5 ms** (361.7 input tok/s, 2.765 ms/tok).
- Breakdown (ms): `experts 1635.0`, `attention 1000.1`, `router 302.4`, `prepare 287.7`, `index 87.9`, `head 4.4`.
- Serialized profile: `copy 389.3 ms/card` (12,738 launches), `vj_ds41_idx_select 27.8 ms/card` (3,968 1-WG launches), `q5k_2048 85.9 ms/card` (114 of 234 launches are `engram_kv` re-read 19 times/layer at `engram_rows=64` with 76 full-cluster host syncs).

## Structural Comparison (3 Architectures Evaluated)
1. **Asymmetric Rank-1 sub-tile pipeline** (DROP): Rank 1 has ~320 ms attention idle time (2/8 vs 3/8 head groups), but Sub-tile B Stage A only provides ~38 ms of work while splitting 512 -> 256 doubles expert passes (+150 ms regression) and raising card 1 token ownership worsens card 1's Gen3 x8 broadcast TX (6.85 GB/s).
2. **Monolithic tile=1024 alone** (DROP): Already tested by `clprefill` (`iq-tile-width`), consumes 604 MB/card VRAM, still pays the 176-row tail pass (avg 2.75 tok/expert), and leaves all ~365 ms of copy/router/engram/index-select bubbles untouched.
3. **TilePipe (SELECTED)**: Unified single-pass layer execution with chunked transient scratch + zero-bubble Stage C/D overlap + batched 2D `idx_select` + 256-row engram + packed dense Q5_K/Q8_0.

## Quantitative Forecast (DERIVED, 100% Exact Arithmetic)
Normalized to 6 prompt inputs (`200` six-input units per 1,200 tokens; `1 ms` at 1,200 = `5 us` per 6 inputs = `0.125 us/layer`):
1. **Single-pass chunked-scratch unified layer (`prefill_experts_pipeline`, -240 ms / -1,200 us per 6 inputs)**:
   - Decouple layer token count (`N` up to 1,280 in 1 pass vs 3 passes `512+512+176`) from transient scratch (`attn_chunk=512`, expert wave scratch `xg/ea/eb` bounded per wave, `ys` packed to `6*N`). Total VRAM ~395 MB/card (< 604 MB of monolithic 1024).
   - Two-point fit from `real3` (`275.4 ms` @ 128 vs `1635.0 ms` @ 1200) gives `148.53 ms/pass`. Eliminating 2 passes (including the 176-row tail) saves up to 297 ms; conservatively book **240 ms** (`30.0 us/layer`).
2. **Zero-bubble Stage C/D overlap (`prefill_router_overlap`, -120 ms / -600 us per 6 inputs)**:
   - Launch `push(x)` concurrently (`wait=false`) with `bf16_5120 router` right after `hcout`, signal a lightweight coherent GTT flag once router scores land, and immediately continue into `shared expert` on own rows without waiting for host sync.
   - CPU polls the flag, runs OpenMP-parallel `screen_six` + expert grouping + cold `fetch(1)` (~12 ms) completely overlapped behind GPU `push(x)` + `shared expert` (~215 ms). Conservatively book **120 ms** (`15.0 us/layer`).
3. **Batched 2D `idx_select` + 256-row `engram` + parallel `compress` (`prefill_prepare_pipeline`, -120 ms / -600 us per 6 inputs)**:
   - Replace 3,968 1-WG `vj_ds41_idx_select` launches with 39 2D-grid launches (`grid.y = o`, all 60 CUs active) and fuse non-source index selection into Stage A (`-60 ms`).
   - Raise `engram_rows` 64 -> 256 (`19 -> 5` chunks, cutting 76 -> 20 host syncs and 4x fewer `engram_kv` reads) + OpenMP parallel `compress` + 3-card `bf16_512` + `wait=false` `push(qa/win)` (`-60 ms`). Conservatively book **120 ms** (`15.0 us/layer`).

Total conservative forecast: **-480 ms** at `n=1200` (`3,317.5 -> 2,837.5 ms`, `361.7 -> 423 tok/s`; `-2,400 us` per 6 inputs).
Packed-dense Q5_K/Q8_0 readers are also required for `abe0f7fd` (`a82dca78`) loader and UPDATE 102 shared holder compatibility, and unlock UPDATE 103 `VJ_CODE_VRAM=1`.

## Validation Plan
- CPU bounds test covering both 3-pass `tile=512` and 1-pass `TilePipe` (`cap=1280`), plus CPU exactness test of packed Q5_K/Q8_0 decode bijection and 2D `idx_select` vs scalar reference.
- Strict gate (`vj_strict_gate.py`) and compiler gate (`iron_rule_compiler_gate.py`) on every new/modified `.hsaco`.
- Paired alternating A/B on 3x MI50 in one shared-holder session (`n=1200`, `fit-code`, 3-pass baseline vs 1-pass TilePipe, resetting between arms) verifying bit-identical final logits, routes, picks, window, and compressed KV.

## Measured Result (`tilepipe1`, commit `c11fde74`, 3x MI50, `S302.place`, `fit-code.in`, `n=1200`, `VJ_CODE_VRAM=1`, `VJ_IQ_TILE_PIPE_AB=1`, 3 alternating pairs)
- **Exactness**: PASS — `window, compressed state, routes, picks and final logits identical` (`bitEq=1` across all 6 runs), `evicted_ms=0`, peak memory `[55, 49, 56] C`, junction `[76, 67, 73] C`.
- **Arm 0 (`tile=512, pipe=0`)**: median **3,434.82 ms** (`3427.24..3439.06`, **349.36 tok/s**) | `experts 1759.74`, `attention 1004.28`, `index 82.86`, `prepare 283.03`, `router 299.58`, `head 4.46`.
- **Arm 1 (`cap=1280, pipe=1`)**: median **2,965.83 ms** (`2963.43..2972.40`, **404.61 tok/s**) | `experts 1501.50`, `attention 1003.46`, `index 43.59`, `prepare 262.79`, `router 152.39`, `head 1.61`.
- **Delta vs Arm 0**: **-468.99 ms** (`-2,345 us` per 6-input unit vs `2,400 us` forecast = **97.7% forecast accuracy**).
- **Delta vs `clprefill` `width14` (`tile=1024`, 3,181.63 ms = 377.16 tok/s)**: **-215.80 ms** (`router -125.6`, `index -54.4`, `experts -38.5`, `prepare -10.2`, `attention +18.5`).
- **Model correction**: `attention` strip overlap (`512+512+176`) was neutral (`1003.5 ms` vs `985 ms` at 1024) because the 3rd 176-row strip hurt `q5k_1280` more than `push_partial_range` overlap saved; Cycle 2 attacks the remaining **2,245 ms** of `tile_gemm` compute (`experts` + `attention`).
