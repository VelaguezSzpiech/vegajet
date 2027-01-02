# Qwen4-35B-A3B Engine — Neon Lane Notes

## UPDATE 29 & 30 Work (2026-12-22, MTP 4-Row Check Step Optimization)

Merged `qwen4/fused` (`8237e08`) cleanly into `qwen4/neon` and implemented one clean, bit-exact commit per kernel for EVERY target in UPDATE 29 (totaling 4,636 us / 10.7 ms of build20's 4-token MTP check step). Did not touch `vj_q4_full_attn.hip` (per UPDATE 30) or `vj_q4_kquant.hip` (owned by `pi`). No GPU jobs run; all numbers below are CPU gate/emulator verified (no forecasts reported as measurements).

### Commits on `qwen4/neon` (above `8237e08`)

| Commit | Target Kernel(s) | Build20 M=4 Cost (MEASURED in `fused/work/quick_merged20/steps.log`) | Optimization Summary | Strict Gate (OFFLINE) | Bit-Exact Test (`memcmp == 0`) |
|---|---|---|---|---|---|
| `6c35ddd` | `vj_q4_gemv_m4_q8`, `vj_q4_gemv_set_m4_q8` | `569.8 + 746.0 + 211.4 = 1,527.2 us` | Zero-LDS, zero-barrier direct-L1D activation loads; `k0 += 2048` issuing both `w0,d0,w1,d1` halves back-to-back before first wait; `rg=1` for `M<=4` (512 WGs for `lin_out`/`full_o` saturating all 60 CUs). | **33 VGPR**, 0 LDS, 0 SCR, 0 FLAT, 0 MUL32 (`PASS <=40 6-wave`) | `test_emu_gemv_m4_exact` (`K=1280,1536,2048,4096`, `M=1,3,4,7`) vs `vj_q4_gemv_m1_q8` |
| `b4e2789` | `vj_q4_router_fused_m4`, `vj_q4_router_topk` | `272.4 + 294.5 = 566.9 us` (80 launches) | Fused 257-WG `M<=4` router (`-40 launches/step`): streams weights once via `buf_ld<...,3>`, last WG runs all `m_cur` rows in parallel (1 wave64/row, zero barriers, zero LDS, 4-ballot lowest-id tie breaking, exact `se0+se1+se2+se3` sum order). Same barrier-free wave64 helper in `vj_q4_router_topk`. | `router_fused_m4`: **26 VGPR**, 68 B LDS; `router_topk`: **17 VGPR**, 0 LDS (`PASS <=40 6-wave`) | `test_emu_router_fused` (6 tie/underflow rounds, F32 & BF16, `M=1,3,4`) vs `vj_q4_router_fused_m1` |
| `765b259` | `vj_q4_moe_up_grp_f32_{q4_q8,q4k_q8,q5k_q8,q5k_q5k}` | `739.3 + 519.8 = 1,259.1 us` | High-occ `grid.x = ff/8` (4x more WGs: 520-624 active WGs vs ~150), zero LDS, zero barriers, 128-bit scalar `MoeTask` load, L1D-cached `x`, overlapped gate+up HBM loads (2 HBM waits vs 16), fast `cnt==1` path loading `x` once across both iters. | **39 VGPR**, 0 LDS, 0 SCR, 0 FLAT, 0 MUL32 (`PASS <=40 6-wave`) | `test_emu_moe_up_dn_grp_f32_exact` (`ff=160,192`, `Q4K/Q5K/Q8`) vs `vj_q4_moe_up_hiocc_*` |
| `0c88528` | `vj_q4_moe_dn_grp_f32_{q4_q8,q5k_q8,q6k_q8,q5k_q5k}` + runtime wiring | `377.9 + 265.1 = 643.0 us` | 128 rows/WG (`grid.x = 16` on TP=3 -> **528 WGs vs 2,624 WGs**, 5x fewer WGs; 4.1x fewer in 32-tok prefill), exact `max_tasks = M*top_k + ceil(M/4)` (33 vs 41), 128-bit scalar `MoeTask`, 1 barrier total (`h_f32 -> LDS` quant), 2 rows issued back-to-back per pair before first wait. Wired paired `f32` grouped MoE path in `q4_runtime.hpp`. | **37–41 VGPR**, 2560 B LDS, 0 SCR, 0 FLAT, 0 MUL32 (`PASS <=40 / 5-wave`) | `test_emu_moe_up_dn_grp_f32_exact` (`ff=160,192`, `Q5K/Q6K/Q8`) vs `vj_q4_slots_*` & `vj_q4_moe_down_f32_*` |
| `6c68bdb` | `vj_q4_moe_reduce` | `217.9 us` | 1-wave/WG (`block=64`, `grid=(32, M)` -> 128 WGs at `M=4` saturating all 60 CUs vs 32 WGs), all 9 `slot_out` loads hoisted via SRD + 9 scalar weights before first wait, exact `0..8` FMA order. | **11 VGPR**, 0 LDS, 0 SCR, 0 FLAT, 0 MUL32 (`PASS <=40 6-wave`) | `test_emu_moe_up_dn_grp_f32_exact` + `test_emu_moe_grouped` + `test_q4_tp3` |
| `d1db592` | `vj_q4_lin_gdn`, `vj_q4_lin_gdn_verify` | `422.2 us` (+`1,685.7 us` in 32-tok prefill) | 1-wave/WG (`block=64`, `grid=(32*v_heads, n_seqs)` -> **384 WGs on rank 0, 320 on ranks 1-2** vs 96/80 WGs eliminating 2x CU tail imbalance), zero LDS, SRD loads for `S` and `qkv`, prefetches `q0/q1` before decay/k-dot/S-update to hide second memory wait. | **43 VGPR**, 0 LDS, 0 SCR, 0 FLAT, 0 MUL32 (`PASS 5-wave`, 6.4 waves/CU << 20 max) | `test_emu_lin_attn` (vs `lin_conv_gdn_m1`), `test_emu_mtp_rounds` (3 verify rounds), `test_emu_mtp_rollback` |

### Full Verification on Final Commit (`d1db592`)

- **Command**: `sh /srv/dev/projects/qwen4-race/fused/work/check.sh /srv/dev/projects/qwen4-race/neon/src /srv/dev/projects/qwen4-race/neon/work/build_final`
- **Logs**: `/srv/dev/projects/qwen4-race/neon/work/build_final/{build.log,test_q4_emu.log,test_q4_tp3.log}`
- **Result (OFFLINE CPU/GATE)**:
  - `build_q4.sh`: **exit 0, 109/109 kernels PASS `tools/vj_strict_gate.py`** (all `<= 48` VGPR, 0 scratch, 0 flat, 0 BFE64) and `vj_q4_engine` linked cleanly.
  - `test_q4_emu`: **exit 0, ALL Q4 GPU KERNEL EMU TESTS PASSED!** (all new `memcmp == 0` bit-exact checks passed).
  - `test_q4_tp3`: **exit 0, merged launches agree with the separate ones** (1-card & 3-card 180-process tests + grouped parity passed).

### Next Step
- Ready for `qwen4/fused` to merge `6c35ddd..d1db592` (`6c68bdb` and `d1db592` follow `0c88528` noted in UPDATE 30) and measure the 4-row MTP check step on the cards.
- Pending next coordinator order after card profile of `d1db592` (remaining unchecked 4-row kernels in build20: `vj_q4_lin_conv` 218 us / 24 WGs, `vj_q4_gemv_bf16_m4` 129 us in check + 1,328 us in 32-tok prefill, or multi-chat `M=8..24` kernels).
