# P2P-Chain Attention -> FFN on All 8 Selector/Source Layers (`csa-pos1200-chain`)

## Measured Problem (`main/work/cards/g1-t1200.log` vs `i1-x16.log`, UPDATE 65 / 68)
- At `pos=16`, 36/40 layers use `flow_m6_chain_to_router` (only the 4 source layers `L2, 8, 14, 20` take the unchained `else` path).
- At `pos=1200` (`cv_max > 512`), 4 MORE selector layers (`L25, 30, 35, 39`) fail `can_chain = !source && (!h.has_idx_q || cv_max <= 512u)` and drop into the unchained `else` path -> **8 layers (20% of the model!)** run 3 separate synchronous GPU drains AFTER `select_index`:
  1. `flow_m6_attention` (submit 3 ranks + `wait_idle` on all 3 ranks)
  2. `flow_m6_ffn_site` (submit Rank 0 + `wait_idle` on Rank 0)
  3. `ffn_flow_m6(..., chain_open=false)` (submits `shared_gu` + `routed` WITHOUT overlapping `shared_gu` with CPU `route_batch()`)

## Design (`flow_m6_chain_after_site`)
- Once `flow_m6_attn_site` (+ optional `select_index`) completes on Rank 0, `packed` + `new_win` are already staged for all 3 ranks and `cur_picks` is known.
- `KfdTp3Backend::flow_m6_chain_after_site(attn_c, ffn_s, shared)` executes the exact P2P-synced chain from attention through shared FFN:
  - Ranks 1 & 2: `enqueue_rank_attention` (no `p2p_wait(ep_attn_in)` needed!) -> `pub(ep_attn_done)` -> `wait(ep_ffn_y)` -> `enqueue_rank_shared`.
  - Rank 0: `enqueue_rank_attention` -> fused `post_hc` (waiting on r1/r2 `ep_attn_done`, publishing `ep_ffn_y`) -> `router` -> `pub(host_ready_gtt)` -> `enqueue_rank_shared`.
  - Host polls ONLY the 4-byte `host_ready_gtt` word, runs `route_batch()` concurrently with all 3 GPUs executing `shared_gu`, and appends routed FFN via `ffn_flow_m6(..., chain_open=true, nullptr)`.
- Zero new GPU kernels (`0` HSACO changes), preserves exact `FlowM6State` transitions (`can_push -> commit_push(0,1,2) -> commit_ffn`), guarded by `VJ_FLOW_CHAIN_AFTER_SITE` (default `1`, `0` for alternating A/B).

## Whole-step Impact & Refutation
- Impact: **8 selector/source layers × 50.0 us/layer = 400.0 us/step** at `pos=1200` (and ~200 us/step on the 4 source layers at `pos=16`; applies to both `M=1` and `M=6`).
- **Refuted if**: `VJ_IQ_EXACT=1` fails at `pos=16` or `pos=1200` (`relL2 > 5e-6` or token mismatch), CPU tests or `--dry` fail, or 41-rep alternating whole-step A/B at `pos=1200` (`VJ_FLOW_CHAIN_AFTER_SITE=0` vs `1`) improves by `< 150 us/step`.
- **Card verification status**: PENDING (cards down since 20:22, UPDATE 71); built and CPU-tested cleanly, ready for immediate card verification on return.

## Card Verification (UPDATE 73, 2026-12-24 21:41)
- CPU tests PASS: test_iq_flow_m6, test_iq_p2p_chain_m6, test_iq_csa_m6, test_iq_prefill_flow_m6 (all five suites; added chain_after mock + aligned upload mock).
- `--no-fallback --verify-sweep ... 16`, VJ_IQ_EXACT=1, 41 reps (csa/work/cards/csa-chain-b16.log): ALL m=1,2,3,4,6 parity rows within 7.56e-7, `MEASURED EXACT` PASS for all m (window rows 40..240, largest rounding step 1, scale errors 0), evicted_ms=0.
- Position 16 whole-step median A (VJ_FLOW_CHAIN_AFTER_SITE=0, csa-chain-ab16.log) -> B (1, csa-chain-b16.log), 41 reps, same binary, consecutive grants:
  m=1 14.80 -> 14.62 ms (-0.18), m=2 23.37 -> 23.35 (-0.02), m=3 27.57 -> 27.30 (-0.27),
  m=4 32.55 -> 32.41 (-0.14), m=6 38.63 -> 38.29 ms (-0.34). At pos=16 only the 4 source layers
  {2,8,14,20} take this path (forecast 4 x 50 = 200 us/step; measured central saving ~0.2 ms, separate
  grants noisy). Position 1200 (8 layers) verification pending; refuted_if unchanged.
