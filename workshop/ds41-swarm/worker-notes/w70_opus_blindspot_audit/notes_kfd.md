# KFD dispatch-overhead audit (raw M=1, TP=3), read-only

Live raw M=1 path: `vm_engine.cpp:16527` submit(i) -> `submit_raw_slice` (26044) -> `Device::submit_group` (kfd_runtime.cpp:3351) -> `stage_raw_prebaked` (3225) -> `submit_cached_prebaked(verify=false)` (3233) -> `submit_prebaked_impl(raw_fast_fences=true, publish_now=false)` (3264/3322).

## Ranked findings

**1. Three full host round trips per token (Engram split). Est. 60-240 us/token avoidable.**
The model has `engram_layer_ids=[1,14]`, so `replay->cuts=2` and there are 3 slices per token (vm_engine.cpp:15731-15757). `EngramStage::run` does submit(i), then read, then **drain all ranks**, then stage, then submit(i+1) (ds41_engram_async_stage.hpp:61-69, drain at vm_engine.cpp:16530-16533). Each boundary idles the GPUs for signal detection, next-slice host prep (bar0 checks, ring copy, kernarg diff x3 ranks), 3 serial flushes/doorbells, and CP fetch plus launch ramp. Older MRI (W48A_3): submit 0.35 + upload 0.2 + prep 0.05 ms/token, all GPU-idle.
Fix: submit the whole token as one group. Gate the Engram copy packet with an AQL BARRIER_AND whose `dep_signal[0]` is a host-owned signal. The host decrements it after writing the rows, and the CP waits in hardware with no CU spin. Use a separate pinned-arena region per cut.

**2. Barrier bit is set on almost every packet. About 0.87 ms/token in total (2.2 us x ~396); the recoverable share is unknown.**
`build_prebaked_specs` sets barrier=1 for every bytecode launch and for direct launches unless `kDirectNoBarrier` (vm_engine.cpp:25770-25779). Only `independent_fp4` siblings drop it (25781-25791). Raw fences also force barrier[0] and barriers on and after collectives (kfd_aql.hpp:133-139). The overlap mechanism `VJ_AQL_CHAIN` defaults to off (vm_aql.hpp:80-86). The raw path also hard-fails it for bytecode launches with "active C2 kernarg chain patch" (vm_engine.cpp:25756-25759), so it is a disabled fast path. Each truly independent pair that gets barrier=0 saves roughly 2-5 us.

**3. (a) 80 BAR0 packets/token carry SYSTEM acquire and release. Est. 80-300 us/token; needs a parity A/B.**
`assign_aql_raw_fast_fences` sets SYSTEM only when `system_collective` is set (kfd_aql.hpp:141-145). The guard requires it (vj_preflight_guards.hpp:240-241). On gfx906 the CP turns SYSTEM acquire into an L2 invalidate and SYSTEM release into an L2 writeback.
Why AGENT may be legal: the payload is PUBLIC|COHERENT, which maps to MTYPE_UC; the flags are UC (kfd_runtime.cpp:888-894, 931-932). The kernels already publish with `s_waitcnt vmcnt(0); __threadfence_system()` (vj_ds41_hc_boundary_fused.hip:12). So the packet-level SYSTEM fence is a redundant second layer. Try AGENT acquire first.
What must stay SYSTEM: the release on the 3 BARRIER_AND completion packets (host signal and result slot).
Every other raw packet is already AGENT, including packet 0, which is legal because kernargs, arena and token buffer are all UC-mapped.

**4. (e) Fence env flags are silently ignored on the raw path.**
`AqlFenceOptions::from_env` (`VJ_AQL_ACQ_NONE`, `RELEASE_NONE`, `ACQ_NONE_BAR0`; kfd_aql.hpp:43-49) is never consulted by `assign_aql_raw_fast_fences`. `VJ_AQL_STRICT_AGENT` is also unused there. `stage_raw_prebaked` always takes raw-fast fences (kfd_runtime.cpp:3264-3266).
So the "ACQ_NONE=1: 0 gain" result tells you nothing if it was measured on raw M=1. The startup line `[aql] rank0 token plan sys/agent/none` (vm_engine.cpp:1519-1535) prints counts from the batch policy, not the raw policy, which is misleading.

**5. Prebaked reuse may not be happening. 0-100 us/token.**
`submit_raw_slice` rebuilds the specs when `copy_grid` or `context` changes (vm_engine.cpp:26061). The kfd shape compare includes `grid_x` (kfd_runtime.cpp:2893). On a miss there is a full memset, implicit-args rewrite into WC VRAM and heap allocations for every slot (3006-3069). The last live MRI (W48A_3) showed `reuse=0` on every token. Re-check with the raw host MRI.

**6. (b, c) Serial publish, 2 PCIe reads per rank. About 4-8 us skew per slice, about 10-20 us/token avoidable.**
The publish loop runs rank 0, then 1, then 2 (kfd_runtime.cpp:3406-3410). Each `aql_flush_vram_writes` does sfence, an HDP write, an HDP UC read **and** a `kernarg_probe` WC-VRAM read (kfd_aql.hpp:381-389). That is 2 non-posted PCIe reads per rank and 18 per token. Rank 2 rings its doorbell about 4-8 us after rank 0, and the first AR of each slice absorbs that skew.
The probe read is redundant when `hdp_flush` exists: the code's own comment (376-377) says the HDP read cannot pass the earlier posted writes. Reordering the loop alone does not help, because rank 2's doorbell stays the critical path.

**7. BARRIER_AND completion packet has SYSTEM acquire. 5-15 us/token.**
See kfd_aql.hpp:216-218 and kfd_runtime.cpp:3457. A SYSTEM acquire on a barrier packet only invalidates L2, so the next slice starts cold. Use NONE acquire and keep the SYSTEM release.

**8. Engram rows are expanded from bf16 to fp32 on the host (vm_ds41_engram_host.cpp:180-186). 5-15 us/token.**
This doubles the host-memory bytes that the slice-start copy packet pulls over PCIe (83 KB/token per MRI). The copy packet is on the critical path.

## Checked and fine
- (b) One wptr store and one doorbell per rank per slice, not per packet (kfd_aql.hpp:441-451).
- Only the BARRIER_AND carries a completion signal (kfd_runtime.cpp:3064, 3184). It is host-polled with `pause`, with no interrupt or event (kfd_aql.hpp:455-474; ctrl page 1620).
- No usleep in the hot path. `yield` only appears in the ring-full and guard paths (429, 481).
- (c) Every rank is staged before any doorbell (3369-3402), so staging adds no skew.
- Ring has 2048 slots, slices are under 1536 packets and are drained each time, so no wrap stalls.
- AllReduce sync is an in-kernel spin on UC flags. There is no host mediation and no cross-queue AQL dependency.
- Per token: 3 `submit_group`s, 9 doorbells, 9 HDP flushes and 9 host signal waits.

## Gap accounting
Findings 1, 3, 5-8 explain roughly 0.2-0.7 ms of the 3.3 ms gap; finding 2 about 0.87 ms. The rest is likely in-kernel BAR0 waits (`sol_mega` "+38 us" x40), reducible only via less skew (findings 1, 6).
