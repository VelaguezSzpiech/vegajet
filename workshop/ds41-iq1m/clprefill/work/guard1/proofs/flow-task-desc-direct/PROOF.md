# Proof: flow-task-desc-direct (clstep Task 1: Direct Routed Task Descriptors)

## Problem (40/40 Layers, All 3 Ranks)
In `M6Verify::ffn_flow_m6` (`core/ds41_iq1m_prefill_m6.hpp`), every layer packs up to 36 routed expert descriptors (`flat_slots`, `flat_tasks`, `tasks`, `single_slots`; `kDescBytes = 7,168 B`) into `host_stage_` (coherent GTT mapped to all 3 GPUs), then launches `kfd_memcpy_u32` on each rank to copy those 7,168 B into `scratch_[r].ed_f32` right before launching the routed GU/Down kernels.
- Measured critical-path cost (`clstep/work/tl16a.arm0.tsv`, `tl1200_cv0.arm0.tsv`): `kfd_memcpy_u32 [routed]` = `416.1 us` (`1@16`), `422.8 us` (`1@1200`), `856.1 us` (`6@16`), `879.7 us` (`6@1200`) across all ranks (including the `new_win` D2H copy; ~`4.8 us/layer` = `192 us/step` at `m=1`, `200-300 us/step` at `m=6` for the descriptor copy launch alone).

## Design (Zero Extra VRAM, Zero Extra Allocations, Default-Off Switch)
- Add opt-in runtime switch `VJ_FLOW_TASK_DIRECT=1` (default OFF; re-read per call so two steps in one process can alternate arms per DIAGNOSIS.md).
- When enabled in `M6Verify::ffn_flow_m6` (and `KfdTp3Backend::flow_m6_ffn_enqueue_routed`), skip `kfd_memcpy_u32` and pass the coherent mapped GTT addresses `b.host_stage_.va + hoff + kDesc*Off` directly in `M6FfnRankBufs`.
- All routed expert kernels (`vj_ds41_iq1m_m6_f32.hip`, `vj_ds41_iq1m_gu_row1_f32.hip`, `vj_ds41_iq1m_m1_f32.hip`, `vj_ds41_iq1m_q1_table.hip`) read `tasks_ptr` / `slots_ptr` via read-only loads (`cptr` / `address_space(4)` scalar K-cache on M6/row1, invalidated by the barrier AQL `AGENT` acquire fence; `host_stage_` is `GTT | WRITABLE | NO_SUBSTITUTE | COHERENT | UNCACHED`, mapped to all 3 GPUs).

## CPU Bounds & Pipelining Safety Proof
- `host_stage_` size >= `1,048,576 B` (checked at entry).
- Descriptor staging region: `[kFlowDescBaseOff .. kFlowDescBaseOff + 6 * kFlowDescSlotStride)` = `[524,288 .. 573,440)`.
  - Rank `r in {0, 1, 2}`, phase `cold in {0, 1}` -> `slot = r * 2 + cold in {0..5}`, `hoff = 524,288 + slot * 8,192` (8 KiB aligned).
  - Sub-buffers inside each 8,192 B slot (`kDescBytes = 7,168 <= 8,192`):
    - `flat_slots`: `[0 .. 1,152)` (36 * 32 B)
    - `flat_tasks`: `[1,280 .. 3,584)` (36 * 64 B)
    - `tasks`: `[3,584 .. 5,888)` (36 * 64 B)
    - `single_slots`: `[5,888 .. 7,040)` (36 * 32 B)
  - Disjoint from `FlowM6Layout [0 .. 524,288)`, `kFlowNewWinD2hOff [573,440 .. 701,440)`, and `FlowVerify::kFlowIdxSelOff [577,536 .. 655,616)`.
  - Verified by `static_assert` and runtime bounds helper `flow_desc_va_in_bounds()` + CPU unit test covering all ranks, hot/cold phases, and out-of-bounds rejection.
- Inter-layer pipelining (`pipe_next = true`) safety: Layer `L`'s routed experts finish before Layer `L`'s `gtt_pub_m6` raises `R1/R2 FfnDone`; Layer `L+1`'s `post_y_attn` waits for `R1/R2 FfnDone` before Attention -> FFN HC -> Router -> `host_ready`; CPU waits on `host_ready` before entering Layer `L+1`'s `ffn_flow_m6`. Thus Layer `L` is guaranteed finished on all 3 cards before Layer `L+1` writes to `[524,288 .. 573,440)`.

## Forecast & Refutation
- Forecast: `-4.8 us/layer` (`-192.0 us/step` at `m=1`, `-200 to -300 us/step` at `m=6`), bounded by `kfd_memcpy_u32 [routed]` (`416.1 us` at `1@16`, `422.8 us` at `1@1200`, `856.1 us` at `6@16`, `879.7 us` at `6@1200`).
- Refuted if paired whole-step A/B (`VJ_FLOW_TASK_DIRECT=0` vs `1` at `pos=16` and `pos=1200`, `m=1` and `m=6`) saves `< 80 us/step` at `m=1`, regresses `m=6`, or fails bit-exactness / `VJ_IQ_EXACT=1`.

## Measured Result
- Pending card A/B run (and `clmega` combined run).
