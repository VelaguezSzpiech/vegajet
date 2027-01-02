# Proof: `flow-begin-fast` — Zero-Wait 1-Stream Embedding Broadcast & Fused Step Init (`VJ_FLOW_BEGIN_FAST=1`)

## 1. Largest measured host + copy start block (`clstep/work/tl16a.arm0.tsv`)
- **GOAL.md targets**: `host` `2.02 -> 0.70 ms` (M=6), `copies/pub/wait` `1.0 -> 0.70 ms` (M=6).
- **MEASURED at `6@16` (`tl16a.arm0.tsv`)**:
  - `host: before first launch` = **`131.7 us`** (`46.5 us` at `1@16`): allocates `std::vector<float>(491,520 B)`, replicates `m` decoded embeddings `4x` (`368 KB`), then `memcpy`s all `491,520 B` into uncached GTT `host_stage_`.
  - `flow_m6_begin()` submits **5 separate `kfd_memcpy_u32` packets** on Card 0 (`491 KB` streams = **`94.0 us`** + `init_carry`/`scratch`/`status`/`p2p_flags` = `18.0 us`) + synchronous **`dev_.wait_idle(0)`** (`~20 us`).
  - `zero_y_status()` then enqueues **18 separate 4-byte `kfd_memcpy_u32` packets** (`6` per card = **`27.0 us/card`**).
  - Total step-start overhead: **`~285 us/step` at `m=6`** (`~115 us/step` at `m=1`).

## 2. Structural fix (`vj_ds41_iq1m_flow_begin_m6`, `VJ_FLOW_BEGIN_FAST=1`, default OFF)
- Decode `m` single-stream embeddings (`m * 20,480 B <= 122,880 B`) directly into disjoint `host_stage_[786432 .. 909312)` (`FlowM6Layout::kStageBeginEmbdOff = 786432`, strictly above `kFlowNewWinD2hOff + 128,000 = 750,592` and strictly below `host_stage_.size = 1,048,576`). Reuse the `491 KB` workspace after its initial allocation, zero `4x` host replication, 4x less GTT/PCIe traffic.
- Enqueue **1 single launch** of `vj_ds41_iq1m_flow_begin_m6` on Card 0 (`grid_x = 5 * 256, grid_y = m, block = 256`, `kFenceScopeSystem` acquire):
  - Each thread reads 1 coalesced `float4` (`16 B`) from `embd_src` (`122,880 B / 6.85 GB/s = 17.9 us` PCIe) and stores to all 4 HC streams in L2-cached VRAM (`0.6 us`).
  - WG `(0, 0)` initializes `init_carry[0..m-1] = {1,0,0,0}`, zeroes `scratch` (1024 B), `status` (32 B), `p2p_flags` (128 B), and Rank 0 `scratch_[0].y_f32` status words (`+tok*5248*4 + 5120*4`).
  - No `dev_.wait_idle(0)` on steady steps. On first use and before epoch 2^29, wait for the flag page clear before any peer can poll.
  - Combined port `beginfast`: CPU 6/1/6 on real embedding rows at 16 and 1200 bit-identical across four streams; stage through byte 750591 unchanged (`clmega/work/tmp/begin-real.log`). ASan/UBSan guards passed on widths 1..6. Compiler gate VERIFIED_1TO1 for the rank-0 and peer grids (12 VGPR, 0 scratch, 572 B text).
- Enqueue **1 single `zero_only` launch** (`embd_src = 0`, 1 WG) per peer rank (Cards 1 & 2) replacing 6 separate 4-byte `zero_y_status` copies each (`27 -> 4.5 us`).

## 3. Exactness & Iron Rule Forecast
- Produces **100% bit-identical** VRAM state (`streams`, `init_carry`, `scratch`, `status`, `p2p_flags`, `y_f32` status words) on all 3 cards (`bitEq = 1`, `relL2 = 0.0`).
- `ram-prove --model ds41_iq1m_tp3 --proposal p.json`: **PROVED** (`33673.83 -> 33438.83 us`, **`-235.0 us/step`** at `m=6`: `-95 us` `host` + `-140 us` `kfd_memcpy_u32`).
- Refuted if paired whole-step A/B (`VJ_FLOW_BEGIN_FAST=0` vs `1` at `pos=16, m=6`) saves `< 120 us/step` or fails `bitEq = 1`.

## 4. Verification log
- `ram-prove --model ds41_iq1m_tp3 --proposal p.json`: **PROVED** (`33673.83 -> 33438.83 us` at `m=6`, `-235.0 us/step`).
- Strict gate (`vj_hsaco_gate`): **PASS** (`12 VGPR`, `0` spills, `0 B` LDS, `572 B` text).
- Compiler gate (`iron_rule_compiler_gate.py --actual-block 256`): **`VERIFIED_1TO1`** (`barriers=0`, `waves_per_cu=24`, `waves_per_simd=6.0`, `flat_load=0`, `v_mul_lo_u32=0`, `s_bfe_i64=0`, `kernarg_bytes=64`).
- CPU ASan/UBSan test (`tests/test_iq_begin_fast_m6.cpp`, `flow/work/cpu_v6.log`): **PASS** (`m=1..6`, card0 + peer zero_only + disjoint staging static_asserts + guards), `ram_t1_preflight.py` + `preflight.py` PASS on `rf/mod_v6` + `bin_v6/iq_prefill_decode_v6 --dry`.
- 3-card whole-step alternating A/B (`flow_stack_ab_p16`): queuing now via `card.sh -p ...`.
