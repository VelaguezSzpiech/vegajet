# neonprefill notes — Mistral 5 Nano Prefill >= 1,000 tok/s (aim 2,000), branch `m5n/neon-prefill`

## State (2026-12-22)
- Worktree: `/srv/dev-bulk/builds/m5n/neonprefill/src` (branch `m5n/neon-prefill`, HEAD `dce6f77`, based on `m5n/wins` @ `ae5702a`).
- Private Iron Rule copy: `/srv/dev-bulk/builds/m5n/neonprefill/work/math_engine` (`seal_specs.py --verify`: PASS 11 sealed files).
- Sealed measured baseline: `work/math_engine/nemochonk_prefill_baseline.json` (sha256 `c20428a20a82ba066ccdf838e128bdc61303f5d17e68d6bdf4ef7abb0a0d465c`).
- Hardware rules strictly enforced: NO chunk >= 64 (`--chunk 1..60` enforced in CLI & per-request JSONL), NO 64x64 GEMM kernel, keep `require_pinned` + `HSA_USERPTR_FOR_PAGED_MEM=0` + latched AR timeout, generic sysfs PCIe width discovery, builds `-j4` max (`-j2` while gpuq active).
- **CURRENT STATUS: BLOCKED on `gpuq: closed: HOLD: safety latch`**.
  - Tripped while our 3-card Wave 2 `synth6m` job (`a4b68928ff7d46209d16233a82b7a208`) was still queued (`waiting`, blocked by 7 earlier jobs from other parties; our job never ran on GPU).
  - All GPU work stopped immediately per hardware safety rules. No hold cleared, no device reset.

## Measured Baseline (3x MI50 `--devices 0,1,2`, `chunk=32`, commit `ae5702a`)
- **6-block synth6m (`base_synth6.log`)**:
  - `p512`: `165.028 ms` (`3,102 tok/s` on 6 blk), ids `[209458, 162755, 195231, 211350]`
  - `p2048`: `662.786 ms` (`3,090 tok/s` on 6 blk), ids `[21766, 236555, 185639, 107038]`
  - `p8000`: `2615.506 ms` (`3,059 tok/s` on 6 blk), ids `[210489, 206723, 105136, 181810]`
- **Real 40-block GGUF (`base_real40.log`, `p512`, `chunk=32`)**:
  - **`prefill_ms = 1214.027 ms` (`421.7 tok/s`, `75.877 ms/chunk`)**, emitted ids `[34, 1073, 2731, 14852]`.
  - Bottleneck ranking (per 32-token chunk):
    1. `vj_prefill_gemm_q8_32x64_kernel`: **36.919 ms (48.7%)**, 328 calls
    2. `vj_m5n_allreduce`: **12.262 ms (16.2%)**, 488 calls
    3. `vj_m5n_moe_down + moe_up`: **11.061 ms (14.6%)**, 56 calls
    4. `vj_m5n_gdp_recur`: **5.069 ms (6.7%)**, 32 calls
    5. Host flush gap (`if (M>4) flush()`): **3.723 ms (4.9%)**, 40 flushes/chunk
    6. `vj_m5n_fmv_bf16` (router): **2.622 ms (3.5%)**, 28 calls
    7. Misc glue/quant/plan/reduce/norm: **3.760 ms (5.0%)**
    8. Sparse attention: **0.42 ms** (`p512`), **~1.7 ms** (`p8000`)

## Proved Proposals (all PROVED in `work/math_engine/prove_prefill.py`)
- `p1_gemm_q8_coalesced`: `-36.5 ms/chk`
- `p2_bar0_ar_overlap`: `-9.8 ms/chk`
- `p3_gdp_recur8_router_gemm`: `-7.1 ms/chk`
- `p4_moe_grouped_prefill`: `-4.8 ms/chk`
- `p5_attn_idx_mtp`: `-0.35 ms/chk` on p512 (+ large >2048 indexer & MTP savings)

## Implemented, Gated & Measured Progress
### Wave 1 (committed `77120da`, built in `work/build_w1`)
- Kernels: `vj_m5n_gemm_q8.hip` (BK=128 32x32/16x32 Q8 GEMM + fused crelu2/splitQ8 + Split-K=4 BF16/F32 router GEMM), `vj_m5n_gdp_prefill.hip` (batched gates/prep/8-WG recur8/finish_q8), `vj_m5n_ar_prefill.hip` (<=32-tile uint4 FP16 BAR0 split-phase overlap + 50/0/50 asymmetric RS+AG), glue/attn/moe prefill helpers, concatenated `qkvo`/`qkvik`/`shdown_latup`, no per-block host flush.
- **Measured 3-card `synth6m` (`work/w1_synth6.log`):**
  - `p512`: `165.028 ms` -> **`69.364 ms`** (`chunk=32`, **2.38x**) / **`64.630 ms`** (`chunk=48`, **2.55x**), exact ids `[209458, 162755, 195231, 211350]`
  - `p2048`: `662.786 ms` -> **`279.719 ms`** (`chunk=32`, **2.37x**) / **`259.589 ms`** (`chunk=48`, **2.55x**)
  - `p8000`: `2615.506 ms` -> **`1139.604 ms`** (`chunk=32`, **2.30x**) / **`1050.932 ms`** (`chunk=48`, **2.49x**)
  - MTP `--draft-test`: **PASS** (`speculative ids match raw`).
  - Parity (`got_w1_40` vs `got_leg_40` vs `ref40`): `b00.mixer_out` `min_cos=1.000000, max_rel=3.08e-4` (exact FP16 wire precision); `final` vs `ref40` `0.999213` (matches legacy `0.999246`, 1.00 router overlap across all MoE layers).

### Wave 2 (committed `dce6f77`, built in `work/build_w2`, ALL 30 kernels pass `vj_strict_gate.py --max-vgpr 48 --src`)
- `vj_m5n_moe_prefill.hip`: parallel prefix-sum `vj_m5n_router_plan_fast` (`24 VGPR`), compact `slot_base` (L2-resident `pmh`/`pmpart`), 3-bucket branch-free `kPItemTok=8` `nchunk=1` MUBUF `32-row x 8-lane` MXFP4 `moe_up_b0/b1/b2` (`27/34/44 VGPR`) and `moe_down_b0/b1/b2` (`30/39/45 VGPR`), fused `vj_m5n_moe_reduce_push_f16` (`31 VGPR`). Zero spills, zero flat ops.
- `vj_m5n_attn_prefill.hip`: 32x-coalesced `vj_m5n_idx_score_batch` (`40 VGPR`, 0 bank conflicts), 6-wave 1-wave-per-head `vj_m5n_attn_chunk_fast` (`39 VGPR`, `10 KB` LDS vs `30 KB`), fused `vj_m5n_attn_merge_q8` (`12 VGPR`), 100% GPU MTP append (`vj_m5n_mtp_prep_q8` `40 VGPR` + `vj_m5n_mtp_norm_q8` `32 VGPR` + `vj_m5n_sattn_prep_kvik` `20 VGPR`). Zero spills, zero flat ops.
- Engine: per-request JSONL `"chunk"` support (`1..60` strictly enforced) so one model load benchmarks all chunk sizes & repeats.
- **Measured 1-card `synth6m` (`work/w2_1card.log`, `--devices 0,0,0`):**
  - `b03.mixer_out` vs W1: **`min_cos=1.000000, max_rel=1.29e-5`**
  - `b03.moe_latent_sum` vs W1: **`min_cos=1.000000, max_rel=1.74e-4`**
  - 100% GPU MTP `--draft-test`: **PASS** (`prefill_ms 13.937 ms` vs `15.961 ms` W1)
  - Exact 4/4 baseline ids on `p512` (`[209458, 162755, 195231, 211350]`) AND `p2048` (`[21766, 236555, 185639, 107038]`), `p8000` exercised batched indexer + sparse attention cleanly.
  - 1-card `p512`: **`101.399 ms`** (vs `111.858 ms` W1 on 1 card, `165.028 ms` baseline on 3 cards).
- **NOT YET MEASURED (blocked by `gpuq: closed: HOLD: safety latch`):**
  - 3-card `synth6m` Wave 2 benchmark & `--profile` (`work/run_w2_synth6.sh`)
  - 3-card REAL 40-block parity vs `wins/work/par40/ref` (`work/run_w2_real40_parity.sh`)
  - 3-card REAL 40-block speed across `512`, `2048`, `8000` tok × 3 repeats at `chunk=32, 48, 60` + `cap_france` & `s2600` (`>2048` sparse attn) `chunk=1` vs `chunk=32/48` parity (`work/run_w2_real40_bench.sh`)
  - 3-card REAL 40-block `--spec mtp --draft-test` (`work/run_w2_real40_mtp.sh`) & `--profile` (`work/run_w2_real40_profile.sh`)
  - Independent Astra audit (`gpt-6.3-astra`), fixes, re-audit.

## Resume Checklist (as soon as owner clears `HOLD: safety latch`)
1. Run `gpuq run --cards 0,1,2 --wait 1500 --max-sec 110 --stop-on-disconnect --purpose m5n-prefill-w2 -- /srv/dev-bulk/builds/m5n/neonprefill/work/run_w2_synth6.sh > work/w2_synth6.log 2>&1`
2. Run `gpuq run --cards 0,1,2 --wait 1500 --max-sec 280 --stop-on-disconnect --purpose m5n-prefill-par40 -- /srv/dev-bulk/builds/m5n/neonprefill/work/run_w2_real40_parity.sh > work/w2_real40_parity.log 2>&1` and verify `python3 src/tools/m5n/m5n_oracle.py cmp --ref /srv/dev-bulk/builds/m5n/wins/work/par40/ref --got work/got_real40_w2 --min-cos 0.998 -v`
3. Run `gpuq run --cards 0,1,2 --wait 1500 --max-sec 280 --stop-on-disconnect --purpose m5n-prefill-b40 -- /srv/dev-bulk/builds/m5n/neonprefill/work/run_w2_real40_bench.sh > work/w2_real40_bench.log 2>&1`
4. Run `gpuq run --cards 0,1,2 --wait 1500 --max-sec 280 --stop-on-disconnect --purpose m5n-prefill-mtp40 -- /srv/dev-bulk/builds/m5n/neonprefill/work/run_w2_real40_mtp.sh > work/w2_real40_mtp.log 2>&1`
5. Run `work/run_w2_real40_profile.sh` if < 2,000 tok/s to lift & iterate on any remaining bottleneck (e.g. chunk pipelining, MoE/GEMM tuning).
6. Run independent Astra audit (`env HOME=$HOME $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high ...`), fix any findings, re-audit, update `work/NOTES.md` and `work/STATUS`.
