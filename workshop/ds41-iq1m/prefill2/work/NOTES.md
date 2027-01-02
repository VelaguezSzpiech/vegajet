# prefill2: notes

## Current State (Cycle 2 ready at `b/tp2`, waiting for PC restart to clear CARD GUARD per UPDATE 112)
- Branch `iq1m/prefill2`, working tree clean, `merge_gate.py . abe0f7fd HEAD` PASS.
- `loop.py prefill2`: Cycle 2 at step **`CARD`** for proof `prefill-gemm-sl1d-db` (claim `2,600 us/6-tok`, `1,538 us` left by measured history).
- **Cycle 1 (`tilepipe1`, commit `c11fde74`) MEASURED PASS**:
  - 3x MI50, `S302.place`, `fit-code.in`, `n=1200`, `VJ_CODE_VRAM=1`, 3 alternating pairs:
    - Arm 0 (`tile=512, pipe=0`): `3434.82 ms` (`349.36 tok/s`)
    - Arm 1 (`cap=1280, pipe=1`): **`2965.83 ms` (`404.61 tok/s`)** — **-468.99 ms** (`-2345 us/6-tok` vs `2400 us` forecast, 97.7% accuracy), beating `clprefill` `width14` (`3181.63 ms`) by **-215.80 ms**, `bitEq=1` across window/KV/routes/picks/logits, `evicted_ms=0`, junction `<=76 C`.
    - Breakdown at `2965.83 ms`: `experts 1501.5`, `attention 1003.5`, `prepare 262.8`, `router 152.4`, `index 43.6`, `head 1.6`.

## Bundled Cycle 2 Build Ready to Run (`work/b/tp2/`, 100% CPU-verified)
All binaries + 146 HSACOs built and verified in `/srv/dev/projects/ds41-iq1m/prefill2/work/b/tp2/`:
1. **Conflict-free `+64 B` (`+16` float) activation strides across all `tile_gemm` inputs** (`5136, 1040, 1296, 4112, 3088, 2064`): fixes 16-way `sL1D` 4-way set thrashing (previously 0% `sL1D` hit rate on `0x5000/0x1000/0x4000/0x3000/0x2000` strides).
2. **Software-pipelined `8+8` / `4+4` `s_load` + `#pragma nounroll` on `i` across all `tile_gemm` formats**: verified in `llvm-objdump` (8 `s_load_dwordx4` overlapped behind 31 back-to-back `v_fmac_f32`; `.text` shrank 3.1x: `gu_iq1s_k16` `16.8 -> 5.5 KiB`, `gu_q1_0_k16` `14.9 -> 4.7 KiB` at 48 VGPR 5-wave).
3. **Paired Gate+Up (`grid.x = 2*half`, `Job::pad = eb - ea`)**: dispatches Gate and Up concurrently on the same 328 KB slice of `at.xg` in L2 and halves `gu` launches.
4. **2-strip `attn_cap = 608`** (`608+592` instead of `512+512+176`), eliminating the 176-row 3rd attention strip.
5. **Streaming double-buffered cold groups in `experts()`** (`2 x 18 = 36` cache slots + coherent GTT `vj_ds41_tile_stamp`): eliminates ~300 full 3-card `c.go(b)` drains per prompt (targets `tl15`'s 135 ms expert residual).
6. **Branchless pipelined `vj_ds41_tile_value` + `2+2`/`4+4` DB `vj_ds41_tile_score` & `vj_ds41_tile_keys`**: eliminates 512 serialized `s_waitcnt vmcnt(1)` stalls in `value` (8 concurrent `global_load`s with incremental `vmcnt(6/4/2/0)`, 64 VGPR, 6012 B) and overlaps `s_load_dwordx8` behind `v_fmac` in `score` (35 VGPR 6-wave, 80 SGPR) and `keys` (31 VGPR 6-wave).
7. **Shared holder (`HOLDER ATTACHED`) + `ram::FaultWatch` + `VJ_IQ_TILE_PIPE_AB=1` (`1024 pipe=0` vs `1280 pipe=1`) + `VJ_IQ_TILE_OVERLAP_AB=1` (`1024 pipe=0` vs `1024 pipe=1`)**.

### CPU Verification Summary (`work/sl1d_db_cpu.log`)
- `HOLDER ATTACHED`: YES (`b/tp2/iq_tile_prefill`).
- `test_iq_tile_bounds`: `PASS 344 tiles, 3301952 launches, every address inside its sub-buffer` (incl. `stream_exp`, `most cold shards held = 108 <= 36*3`, `live leases = 0`, multi-tile `n=2400`).
- `S302 dry`: PASS for `cap=1280` (`466 MB` private + `76 MB` mailbox) and `cap=1024` (`392 MB` private + `68 MB` mailbox).
- `vj_hsaco_gate`: `146/146` PASS.
- `vj_strict_gate.py --max-vgpr 64` (no `--audit`): `56/56` tile `.hsaco`s PASS, 0 spills, 0 flat, 0 mul32, 0 bfe64.

## Exact Commands to Run Immediately After PC Restart Clears CARD GUARD
1. **1-card exactness & TMAC/s verification** (`-c any`, ~15 s):
   ```sh
   VJ_LANE=prefill2 /srv/dev/projects/ds41-iq1m/card.sh -c any -t 60 -p prefill-gemm-sl1d-db \
     -d "Verifies CPU-double exactness and measures per-kernel TMAC/s of sL1D DB paired tile_gemm and pipelined score/value kernels on one MI50" sl1d_probe2 -- \
     sh -c 'env VJ_CODE_VRAM=1 /srv/dev/projects/ds41-iq1m/prefill2/work/b/tp2/iq_tile_probe /srv/dev/projects/ds41-iq1m/prefill2/work/b/tp2/mod && env VJ_CODE_VRAM=1 /srv/dev/projects/ds41-iq1m/prefill2/work/b/tp2/iq_tile_ops_probe /srv/dev/projects/ds41-iq1m/prefill2/work/b/tp2/mod'
   ```
2. **3-card shared-holder alternating A/B** (`1024 pipe=0` vs `1280 pipe=1`, `bitEq=1`, ~40 s with holder):
   ```sh
   VJ_LANE=prefill2 /srv/dev/projects/ds41-iq1m/card.sh -c 0,1,2 -t 180 -p prefill-gemm-sl1d-db \
     -d "Measures bundled sL1D DB paired tile_gemm + streaming experts + pipelined attention at 1200 tokens with bitEq=1 against width=1024" sl1d_db1 -- \
     env VJ_CODE_VRAM=1 VJ_IQ_TILE_PIPE_AB=1 VJ_IQ_REPS=3 VJ_IQ_PAUSE_SEC=5 \
     /srv/dev/projects/ds41-iq1m/prefill2/work/b/tp2/iq_tile_prefill \
     /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
     /srv/dev/projects/ds41-iq1m/iq1s/work/place/S302.place \
     /srv/dev/projects/ds41-iq1m/prefill2/work/b/tp2/mod \
     /srv/dev/projects/ds41-iq1m/clprefill/work/in/fit-code.in 1280 1200
   ```
3. **Follow-ups after `sl1d_db1` lands**:
   - Close Cycle 2 (`loop.py prefill2 CARD sl1d_db1` + `LEARN`).
   - Run `VJ_IQ_TILE_OVERLAP_AB=1` (`1024 pipe=0` vs `1024 pipe=1`) and multi-tile `n=2400` check per Coordinator 01:32, and merge `mega6` (`clmega f174b892`, UPDATE 110) before Cycle 3.
