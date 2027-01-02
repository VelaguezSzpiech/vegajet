# neon220 lane notes — Mistral 5 Nano RAW M=1 >= 220 tok/s (branch `m5n/neon-raw`)

## Live Status (2026-12-22 04:10)
- **HEAD:** `8bc05f9` on branch `m5n/neon-raw` (`/srv/dev-bulk/builds/m5n/neon220/src`).
- **Real model:** `/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf` (installed & verified; `router_all_exact_bf16: true`, 52 GiB).
- **Private Iron Rule copy:** `/srv/dev-bulk/builds/m5n/neon220/work/math_engine` (`seal_specs.py --verify`: PASS 11 sealed files).
- **Mandatory safety rules:** `gq3.sh` for all 3-card jobs, `cool_down()` between requests (HBM > 64 C -> <= 57 C), max ~100 s continuous load per job, chunk <= 32 only.

## Silicon-Verified & Audited Milestones
1. **V1 (`16651a3`, preserved in `work/build_v1/`):**
   - **Independent Astra Audit Round 6: `VERDICT: PASS` (0 P0, 0 P1).**
   - Shared `tools/m5n/m5n_flush_fsm.hpp`, `AsyncDiagChannel`, fail-closed `nonblocking_pipe_write`, `SIGPIPE`/`SIGXFSZ` guards, always-lock-free atomic stop latch, `pthread_sigmask` on consumer thread, `System::require_pinned` + `HSA_USERPTR_FOR_PAGED_MEM=0`.
   - 6-block `synth6.gguf` 3-card parity: **39/39 oracle taps PASS** (`final min_cos 0.999462`, `router_ids min_overlap 1.00`).
   - 6-block A/B: `host-KA` 716.22 tok/s (`89.358 ms/64`) -> `--vram-kernarg` **768.51 tok/s** (`83.278 ms/64`, bit-identical 65/65 IDs).
   - 12-layer REAL weights (`--vram-kernarg`): **470.22 tok/s** (`136.106 ms/64`, `2.127 ms/tok`).
2. **V2 (`9b7600b`, measured on 3x MI50 via `gq3.sh` `task-701`):**
   - 6-block `synth6.gguf` V2 parity: **39/39 oracle taps PASS** (`final min_cos 0.999459`, `router_ids min_overlap 1.00`).
   - 6-block A/B (`--vram-kernarg`): V1 763.18 -> **V2 830.83 tok/s** (`77.031 ms/64`).
   - 12-layer REAL weights (`--vram-kernarg`): V1 470.22 -> **V2 511.18 tok/s** (`125.201 ms/64`, `1.956 ms/tok`).
   - **Real 12-layer V2 `--profile` (`work/gpu_v2_r12_ab.log`) proved huge wins AND pinpointed 5 exact bottlenecks:**
     - Proven wins: `gdp_step8/64` **`7.01 us`** (vs `wins` `11.54-14.20 us`), `stage_moe_lat_sh_up/44` **`10.45 us`** (hides all 28 latent BAR0 syncs), `moe_down_m1/240` **`12.21 us`** (vs `wins` `18.33 us`), `moe_up_m1/220` **`13.27 us`** (vs `wins` `15.62 us`).
     - Pinpointed bottlenecks fixed in V3:
       1. `router_topk` (`19.62 us` stalling `gdp_step_topk/65`) -> 4-wave DPP `router_topk` (`~3.5 us`, IEEE-exact `expf`, 0 `rs` shuffles).
       2. Unmerged `ar_recv_wm` + `moe_down_m1` (`22.28 us`) & SAttn `attn_chunk64` (`24.24 us` 1-wave!) + `idx_prep` + `moe_up` (`41.71 us`) -> true single-AQL `stage_ar_moe_down_v3` (`241` WGs @ `block=256`: 1 WG 256T coalesced AR + 240 WGs full-60-CU `moe_down_m1`!), `stage_sattn_mid_v3` (`37/38` WGs), `stage_sattn_attn_up_v3` (4-wave coalesced `attn_chunk64_256t` || `idx_prep` || `moe_up_m1`), `stage_sattn_merge_down_v3`, `stage_sattn_o_lat_v3`.
       3. Scattered 1-lane-per-wave BAR0 direct-push (`22.80 us` down, `13.45 us` hnorm) & double `S` re-read in `ar_recv_wm_cells` (`11.26 us`) -> fast 4-row-burst LDS local FP32 GEMVs (`gemv_q8_local_v3`, `gemv_q8_hnorm_local_v3`) + zero-re-read 1024T coalesced `ar_recv_wm_cells_3072`.
       4. 2-row-in-flight `dot4_q8_64` (`stage_open_gdp` `40.81 us`, `argmax_v2` `350.3 us`) -> true 4-row-in-flight SGPR-`soffset` + LDS `xq/xs` `dot4_q8_64_lds` (`buffer_load_dwordx4 x4` + `buffer_load_ushort x4` back-to-back, 0 spills, OOB-safe).
       5. Inter-token host gap -> double-buffered `StepState[2]` + Token-Ahead AQL Ring Prep (`prep_replay` / `fire_prepped` / `cancel_prepped`).
3. **V3 (`8bc05f9`, built in `work/build_v3/`, 12L silicon validation queued as `m5n-neon-v3-r12`):**
   - Split cleanly into `vj_m5n_v2_sol.co` (<52 KiB) + `vj_m5n_v3_sattn.co` (<40 KiB); unioned `lpv[3*256]` with dead `{lq,lqs}` (`7216 -> 4608 B` LDS, 0 RSRC1 SGPR padding).
   - **41/41 kernels across all 8 `.co` modules PASS `vj_strict_gate.py --max-vgpr 40`** (0 scratch, 0 spills, 0 flat ops, 0 BFE64).
   - **Full Iron Rule Compiler Gate (`work/run_compiler_gates.py`): 41 unique symbols, 66 distinct 3D shapes across 48 histograms (24 V1 + 24 V3), 0 resource/ISA/RSRC1/text-section/contract drift, 12/12 negative controls PASS.**
   - **CPU SIMT Tests 1–9, 11, 12 PASS** (covering every V3 kernel, 3-rank bitwise S invariance, P0-1 abort safety, fast DPP `router_topk`, 4-wave `attn_chunk64_256t`, and OOB-safe `argmax_v2`).
   - 40-layer dense V3 AQL packet count: **275 packets** (down from 555 V1 / 335 V2). Projected 40L speed: **~3.95–4.30 ms/tok (232–253 tok/s)**.

## Immediate Next Steps
1. Wait for `m5n-neon-v3-r12` (`gq3.sh`) 6-block 39/39 parity + 12L real-weight V1 vs V3 A/B + V3 profile; sync `build_v3` -> `build_opt` cleanly after it completes.
2. Run single-load 40-layer REAL-WEIGHT benchmark (`work/gpu_v3_real40.sh`: V1 baseline + V3 on `capital`, `prose`, `code` + 40L V3 `--profile`) via `gq3.sh` (`MAXSEC=240`) and verify **>= 220 tok/s** + exact token/text correctness against `wins/work/full29.log`.
3. If any 40L stage is slower than forecast, iterate once from the real 40L profile; once >= 220 tok/s is measured on 40 real layers, seal the measured 40L NemoChonk baseline in private `work/math_engine`, record all runs in `catalogs/neon220_ledger.jsonl`, run final `run_compiler_gates.py`, and run Final Independent Astra Audit until `VERDICT: PASS`.

## Coordinator notes (preserved)
- COMMON.md UPDATE 9-10: keep `System::require_pinned` + `HSA_USERPTR_FOR_PAGED_MEM=0` in `m5n_hsa.hpp` (hang guard for card 45).
- COMMON.md UPDATE 19: keep `cool_down()` between requests (HBM > 64 C -> <= 57 C), max ~100 s continuous load.
- COMMON.md UPDATE 23: prefill chunk <= 32 only.
- COMMON.md UPDATE 28: long prompts up to 5064 tokens verified working; UPDATE 25 alarm withdrawn.
