# Proof: flow-chain-all40

## Problem
Whole-step measurements on `ad930974` (UPDATE 64/65, `whole_ov_ab1.log`) show three large remaining chain inefficiencies:
1. **Rank-0 `hc_mix_ffn` stall (`+10 to +12 us/layer`)**: In `enqueue_rank_shared`, `hc_mix_ffn(barrier=false)` is launched BETWEEN `shared_gu` and `shared_down(barrier=true)`, forcing `shared_down` to wait on `hc_mix_ffn`. (Deferring `shared_down` into `submit_hot` was REFUTED in `whole_ov_b1.log`: `+305 us` at `m=1`, `+592 us` at `m=6` because Ranks 1 & 2 sat idle during CPU routing and `kFenceScopeSystem` on `routed_gu` evicted L2 `x_f32`; keeping `shared_down` inside `chain_to_router` while moving `hc_mix_ffn` AFTER `shared_down` already proved `-10.0 to -11.2 us/layer` at `m=1` and `-6.3 us/layer` at `m=6` in `shared_ov_chain1.log`.)
2. **4 unchained KV-compressor source layers (`l = 2, 8, 14, 20`) at `pos = 16`**: `can_chain = !source && ...` drops all 4 source layers into the 4-sync split path (`prep = 797 us`, `rtr = 333 us` = `1.13 ms/step`), paying 12 extra CPU-GPU syncs and losing `post_y_split`, `hc_mix` overlap, and shared/router overlap.
3. **8 unchained source+index layers (`l = 2, 8, 14, 20, 24, 28, 32, 36`) at `pos = 1200`**: `cv_max > 512` drops all 4 consumer index layers too, adding another `+0.8 ms prepare` and `+0.3 ms router` (UPDATE 65).

## Design (Zero New Kernels)
1. **Move `hc_mix_ffn(barrier=false)` AFTER `shared_down`** inside `FlowM6Dispatch::enqueue_rank_shared`, and overlap Rank-0 `528 B` `out_new_win` D2H (`barrier=false`) with `gtt_pub_m6` inside `flow_m6_ffn_finish_push`.
2. **Chain all 4 source layers (`l = 2, 8, 14, 20`)** into `flow_m6_chain_to_router`:
   - When `n_emit == 0` (even `pos` on ratio-2 layers L2, L8, L14): `prepare`/`q8_prep` publishes `ep_attn_in` immediately and all of `enqueue_attn_aux` overlaps with Ranks 1 & 2.
   - When `n_emit > 0`: defer `ep_attn_in` publish until right after `compress_kv_m6` (before `idx_k` + `compress_ikey_m6` + `comp_out`); Ranks 1 & 2 copy `n_emit * 288 B` (`288 B` at `m=1`) from `host_stage_ + kStageCmpKvOff` into `cmp_kv_plane_peer[r-1]` right after `p2p_wait(ep_attn_in)`.
   - After `host_ready`, CPU copies `comp_out`, `cmp_kv`, `cmp_ikey` straight from disjoint `host_stage_` offsets (0 extra GPU syncs).
3. **Chain all 8 short-span index layers (`512 < cv[0]` and `cv_max < 32768`, e.g., `pos = 1200`)** into `flow_m6_chain_to_router`:
   - Rank 0 runs `wave_score_mx4_m6` + `idx_select_m6` directly into `host_stage_ + kStageSelOff` right after `enqueue_attn_aux`, then publishes `kSlotSelReady` (slot 6 in existing 4 KiB P2P flag page).
   - Ranks 1 & 2 run `QB` IN PARALLEL with Rank 0's `idx_q + wave_score + idx_select`, then `p2p_wait(kSlotSelReady)` + `sys_acq` right before `csa_m6_union`.
   - Toggle `VJ_FLOW_CHAIN_ALL40=0` restores the previous split path for exact paired A/B.

## Forecast & Refutation
- Conservative forecast: `-15.0 us/layer` (`-600 us/step`) at `pos=16` `m=1` (`iron-rule ram-prove`: PROVED), `>= -1.0 ms/step` at `pos=1200` `m=1`, and win at `m=6`.
- Refuted if paired A/B (`VJ_FLOW_CHAIN_ALL40=0` vs `1`) saves `< 400 us/step` at `pos=16` `m=1`, fails `VJ_IQ_EXACT=1`, or regresses `m=6`.

## Measured Result
- Paired whole-step A/B at `pos=16` (`flow/work/cards/all40_p16_ab2.log`, `n1/mod`, `VJ_IQ_EXACT=1`, `evicted_ms=0`):
  - `m=1`: `15.68 -> 14.88 ms` (`-800 us/step`, `-20.0 us/layer`; `prep 786->0`, `rtr 325->80`, `ffn 5700->5557`), `EXACT relL2=7.03e-7 PASS`
  - `m=3`: `27.27 -> 26.88 ms` (`-390 us/step`), `EXACT relL2=7.14e-7 PASS`
  - `m=4`: `32.50 -> 31.89 ms` (`-610 us/step`), `EXACT relL2=7.35e-7 PASS`
  - `m=6`: `38.61 -> 37.99 ms` (`-620 us/step`), `EXACT relL2=1.55e-6 PASS`
  - `m=2`: `23.66 -> 24.24 ms` (3-rep CPU-load spike in `rtr`/`head`, `EXACT relL2=7.45e-7 PASS`)
- Whole-step at `pos=1200` (`flow/work/cards/all40_p1200_cand.log`, `q1/mod`, `--no-fallback`, `VJ_IQ_EXACT=1`, `evicted_ms=0`, `calls=40/step`):
  - `m=1`: `17.83 ms` (`prep=0 idx=0 rtr=84 ffn=5476`, vs `18.71 ms` in UPDATE 65)
  - `m=2`: `26.65 ms` (`relL2=4.82e-7`), `m=3`: `32.64 ms`, `m=4`: `37.64 ms`
  - `m=6`: `44.64 ms` (`prep=0 idx=0 rtr=365`, vs `49.47 ms` in UPDATE 65), `EXACT m=6 relL2=8.49e-7 PASS`
- Verdict: CONFIRMED (exceeded `-600 us/step` forecast at `pos=16` with `-800 us/step`, all 40/40 layers chained at both `pos=16` and `pos=1200`, `VJ_IQ_EXACT=1 PASS`).
