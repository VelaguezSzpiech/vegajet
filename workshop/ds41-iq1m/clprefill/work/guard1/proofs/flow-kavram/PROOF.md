# Proof: `flow-kavram` — Prebuilt 40-Layer AQL Kernargs in Per-Rank Coherent VRAM

## Combined build (adapted from flow c328359a)

MEASURED by flow at position 16 (`kavram_ab_p16`, 40 alternating pairs):
14.019 → 13.671 ms M1, 37.329 → 37.074 ms M6, exact and bit-equal. The
600 us M1 forecast below was optimistic: use 347 us for planning at 16.
This is the same idea as mega-p4, not additive. No claim for packing alone.
The earlier clmega allocation already used coherent VRAM, but reserved every
rank's slots on every card. `pool` now reserves only local slots and `kavram`
selects them per arm. Instead of the two fixed arms below we retain a separate
slice for every arm: entries = 40 × (6 for a single arm, otherwise 3 × arms).
Each slot is 512 B; allocation, writer and HDP readback share rank_ka_offset.
CPU check (work/tmp/pool.cpp): 1..24 arms, all ranks, all slots contiguous
and within bounds. Real-weight state checks: work/tmp/state7.long and state21.long.

## 1. Measurement Basis (`MEASURED`, `clstep` `lb3` bench & `tl16a`/`tl1200` traces)
- From `clstep/work/NOTES.md` & Coordinator 23:18:
  - One-card launch cost with GTT vs VRAM prebuilt kernargs (`lb3`):
    - 120 WGs: `4.14 -> 1.56 us/launch` (`-2.58 us/launch`)
    - 240 WGs: `4.01 -> 2.01 us/launch` (`-2.00 us/launch`)
    - 1 WG: `1.62 -> 1.31 us/launch` (`-0.31 us/launch`)
  - With barrier packets, launch cost and kernarg fetch sit inside each kernel's measured critical-path time (`dense_q5k_row1`, `dense_q5k_gu_row1`, `dense_q8_0_row1`, `post_y_m6`, `hc_mix_m6`, `prepare_m6`, `bf16_k4_m6` > 5.6 ms at `1@16` and > 7.6 ms at `1@1200`).
  - ~620 of 820 launches/step on Card 0 are prebuilt AQL packets in `flow_m6_chain_to_router`, giving a forecast range of `0.2 to 1.6 ms/step` (`ESTIMATE`).

## 2. Mechanism & Memory Bounds (`DERIVED`)
- Add `Device::alloc_vram_host(gpu_idx, size, out)` (CPU-mapped BAR0 `VRAM | WRITABLE | NO_SUBSTITUTE | PUBLIC | COHERENT` + HDP flush page) and `Device::flush_host_vram(gpu_idx, probe)` (`sfence` + `*hdp_flush = 1` + `__sync_synchronize` + BAR0 readback) from `iq1m/clstep c92c64ff`.
- Compact per-rank allocation inside `enable_flow_m6()` when `VJ_FLOW_KA_VRAM` is `"1"` or `"pool"` (default OFF):
  - Rank 0 (`cap=32`): `6 * 40 * 32 * 512 B = 3,932,160 B` (`3.75 MiB`).
  - Ranks 1 & 2 (`cap=24`): `6 * 40 * 24 * 512 B = 2,949,120 B` (`2.81 MiB` each).
  - Dedicated 2-arm `flow6_aql_cache_` (`480` entries: arm 0 = GTT, arm 1 = VRAM) so alternating `VJ_FLOW_KA_VRAM=0` vs `1` inside one process gets 100% cache hits on both arms with zero thrashing.
- Before `enqueue_prebuilt_aql`, flush each rank's VRAM kernarg slice with `dev_.flush_host_vram(r, probe)` so every patched epoch/CV/plane VA is visible to the GPU before doorbell ring.
- Zero kernel changes; 100% bit-exact vs GTT kernargs (identical kernels, identical packets, identical argument bytes).

## 3. Iron Rule Forecast (`DERIVED`)
- `iron-rule ram-prove --model ds41_iq1m_tp3 --proposal p.json`: **PROVED** (`24141.77 -> 23541.77 us`, `-600.0 us/step` = `-15.0 us/layer` at `rows=1`; card memory `32,007 / 31,524 / 32,006 MB <= 32,427 MB`).

## 4. Refutation Condition
Paired alternating whole-step A/B (`VJ_FLOW_KA_VRAM=0` vs `1` at `pos=16` and `pos=1200`, `m=1` and `m=6`) saves `<150 us/step` at `m=1` or fails exactness / bit-equality.
