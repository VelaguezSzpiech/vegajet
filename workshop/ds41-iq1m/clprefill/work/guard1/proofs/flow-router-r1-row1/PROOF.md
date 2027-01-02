# Proof: flow-router-r1-row1 (UPDATE 68: Move Card 0 Work + 1-Row Router Fusion)

## Problem (40/40 Layers)
1. **Card 0 bottleneck in FFN**: After `post_y_ffn` pushes `y_f32` directly into Card 1 (`scratch_x_[1]`) and Card 2 (`scratch_x_[2]`) and flips `ep_ffn_y`, Card 0 runs `bf16_k4_m6` (`~18 us`) + `gtt_pub_m6` (`~5 us`) + `shared_gu` (`19 us`) + `shared_down` (`13 us`) + `hc_mix_ffn` (`~15–20 us`) = `~70–75 us`, while Card 1 runs ONLY `shared_gu + shared_down` (`32 us`) and sits idle. Meanwhile `blk.L.ffn_gate_inp.weight` (`384 x 5120` BF16, `3.93 MB/layer`) is **already `DenseSplitMode::Replicated`** across all 3 cards in `RamImage` (zero extra VRAM!).
2. **1-row BF16 router inefficiency**: `vj_ds41_iq1m_bf16_k4_m6` launches `192 WGs x 4 waves` (`60*3 + 12` tail round), reloads the 20 KB activation vector `192` times (`3.84 MB` L2 traffic), and requires a separate `vj_ds41_iq1m_gtt_pub_m6` launch (`~4–5 us` launch + barrier) on all 40 layers.

## Design (Zero Extra VRAM, 1,584 B Cold-Cache-Friendly Kernel)
1. **Stationary-activation 1-row fused router+publish kernel (`vj_ds41_iq1m_bf16_row1_pub_m1` in `vj_ds41_iq1m_bf16_m6.hip`)**:
   - `60 WGs` (`1 WG/CU`, zero tail round) x `320 threads` (`5 waves`), each lane holds `16` stationary FP32 activations (`4 x float4`) in VGPRs -> covers all `cols = 5120` with **0 K-loop**, `1`-row software weight prefetch, pure-DPP 64-lane reduction, `1` barrier total, and fused last-WG coalesced `uint4` GTT publish + `__threadfence_system()` + `host_ready` epoch store!
   - Compiled gfx906 metrics (final guarded object `fb0cf457...`): **35 VGPR**, **46 SGPR**, **164 B LDS**, **0 B spill**, **1,584 B `.text`** (`< 1/10th` of 16 KiB L1 I-cache, avoiding UPDATE 66 cold-cache regression), **0 flat**, **0 `v_mul_lo_u32`**, **0 BFE64**; `block_size=320`, `kernarg_bytes=72`, compiler gate `VERIFIED_1TO1`.
2. **Move 40-layer BF16 router from Card 0 to Card 1**:
   - Expose `lh.router_w_r1 = tr->handle[1]` in `Ds41Iq1mEngine` + `FlowM6FfnSite::router_w_r1` and load `vj_ds41_iq1m_bf16_m6.hsaco` onto Rank 1 in `enable_flow_m6`.
   - In `flow_m6_chain_to_router`, when `router_w_r1 != 0` and Rank 1 has the BF16 router kernel (`VJ_FLOW_ROUTER_R1 != 0`):
     - Card 0 skips `ffn_router` and goes straight from `post_y_ffn` into `shared_gu + shared_down + hc_mix_ffn` (`~47 us`).
     - Card 1 wakes on `ep_ffn_y`, copies `y_peer` -> `scratch_[1].x_f32` with SYSTEM acquire (existing step in `enqueue_rank_shared`), runs `ffn_router` from local `scratch_[1].x_f32` into local `scratch_[1].ed_f32` (`arrive_va = flow6_ws_layout_[1].csa_status + 16`, publishing 384 logits + `host_ready` epoch to GTT host staging), then `shared_gu + shared_down` (L2-hot `x_f32`). The AQL prebuilt cache patches the rank-1 router epoch on hit; peer packet capacity raised 16 -> 24 (`kFlowAqlPeerCap`, pool 80 slots/layer).
     - Fully integrated into the 40-layer prebuilt AQL packet record+replay cache!
   - Toggles: `VJ_FLOW_ROUTER_R1=1` (default off; moves router to Card 1), `VJ_FLOW_ROUTER_ROW1=1` (default off; uses fused `bf16_row1_pub_m1` at `m=1`). Both are re-read in `flow_m6_begin()` so arms can alternate step-by-step inside one process (DIAGNOSIS.md).

## Forecast & Refutation
- Critical-path bounded forecast (UPDATE 80): `bf16_k4_m6` takes `463.4 us` at pos=16 and `670.3 us` at pos=1200 on the measured critical path (`clstep` trace `tl16a`/`tl1200_cv0`). Claim: `-11.5 us/layer` (`-460.0 us/step`, `<= 463 us` at pos=16 and `<= 670 us` at pos=1200) at `m=1` (`iron-rule ram-prove`: PROVED, `25263.77 -> 24803.77 us`).
- Refuted if paired whole-step A/B (`VJ_FLOW_ROUTER_R1=0 VJ_FLOW_ROUTER_ROW1=0` vs `1` at `pos=16` and `pos=1200`) saves `< 150 us/step` at `m=1`, fails `VJ_IQ_EXACT=1`, or regresses `m=6`.

## Measured Result
- CPU: `test_iq_bf16_m6` (row1 parity 384/512 rows + publish bit-equality + missing-arrive guard + all m=1..6 BF16/k4 cases) PASS; `test_iq_flow_m6`, `test_iq_p2p_chain_m6`, `test_iq_prefill_m6`, ASan/UBSan `test_aql_pipe_cpu` PASS.
- Gates: strict gate PASS on all 3 kernels in the module; Iron Rule compiler gate `VERIFIED_1TO1` on `vj_ds41_iq1m_bf16_row1_pub_m1` (35 VGPR / 164 B LDS / 1,564 B text / block 320 / kernarg 72).
- First card probe `router_r1_probe1` (rf/mod_v1 pre-DPP-fix): row1 timing 12.69 us/layer vs router_k4_pub 13.77 us at m=1, but row1 parity failed `relL2=9.87e-1` (missing `s_nop 1` between single-accumulator DPP instructions on gfx906); fixed in source and rebuilt (`hardware object 1fc5238f` -> `fb0cf457d347dca6b83c61b0950a11b3c9eb1df40b21357c202d3f8e43f13bea`). CPU rerun PASS.
- Card A/B (queued, see TRIALS.md): paired `--no-fallback --verify-sweep` at pos=16 and pos=1200, `VJ_IQ_EXACT=1`, baseline `VJ_FLOW_ROUTER_R1=0 VJ_FLOW_ROUTER_ROW1=0` vs candidate `=1`; whole-step result pending card grant.

## Combined integration of flow 7595e7d4
MEASURED flow/k4pub_gpu_probe2: 120 groups row1 10.29 us vs k4+publish 15.32 us, exact against its CPU oracle. The measured stack at 16 (flow_stack_ab_p16b) showed about 495 us incremental M1, but unequal control bits. Do not treat this as a promotion. Retain the original 460 us whole-step bound for the move, no additional credit for grid or fences. DERIVED 384 = 120 × 3 + 24; every group writes 3 or 4 rows, final group resets the counter after 120 arrivals. The K4 fused publisher remains excluded.
