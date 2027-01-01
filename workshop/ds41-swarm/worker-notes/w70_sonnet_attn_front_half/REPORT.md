# W70 — attention front-half: sol_dual / sol_csa(+woa)  (offline, CPU + compilers only)

No GPU, `/dev/kfd` or `gpuq` was used and the repo was not modified. Everything is in this directory.
**Nothing here was run on silicon.** Bit-exactness is argued by construction and checked on the CPU
(below); the speed numbers are static projections, not measurements.

## Deliverables
| file | what |
|---|---|
| `vj_ds41_sol_dual.hsaco` | drop-in, symbol `vj_ds41_sol_dual` (sha256 `798bcda9…3f29`) |
| `vj_ds41_sol_csa.hsaco` | drop-in, symbols `vj_ds41_sol_csa` + `vj_ds41_sol_csa_woa` (sha256 `771092d7…aa1d`) |
| `src/` | changed sources (4 repo files + 2 new headers); `w70_attn_front_half.patch` = same as a diff vs the repo |
| `verify.sh` | rebuilds, checks byte-identical, runs CPU oracle + emulation proof + both gate invocations |
| `tests/test_w70_cpu.cpp`, `dpp_tree_check.py`, `ophist.py`, `build.sh`, `meta.sh` | oracle / proof / tooling |

Build flags are the repo's (`hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, TheRock 7.12), plus `-I ops/kernels`
so the staged copies resolve their sibling includes.

## Gate results (`vj_strict_gate.py --max-vgpr 40 --gate-bin-dir build-gpu`, also with the CMake kernarg map and source scan)
| kernel | VGPR | LDS (before → after) | spills | FLAT | MUL32 | verdict |
|---|---|---|---|---|---|---|
| sol_dual | 40 | 6,644 → 6,644 B | 0 | 0 | **3 → 0** | PASS |
| sol_csa | 38 | 10,360 → 10,368 B | 0 | 0 | 0 | PASS |
| sol_csa_woa | 40 (was 38) | **15,484 → 10,372 B** | 0 | 0 | 0 | PASS |

`--audit`: DRAIN OK, HAZ 0 for all three (unchanged). x4/wait is still an advisory flag, as in every previous wave: dual 2.07 → 2.15,
woa 0.29 → 0.30 (that ratio is not the right metric for woa, see below). Dual load-use distance 14.7 → 30.9 instructions.

## Focus 1 — why sol_dual "uses 20,720 B LDS": it does not, any more
`build-gpu/hsaco/vj_ds41_sol_dual.hsaco` is a **stale artifact**: built 2026-12-18 01:09, while `vj_ds41_sol_dual.hip` /
`vj_ds41_hc_pre_v2.hip` were last changed at 12:42. Building the *current* source unchanged gives **6,644 B LDS, 40 VGPR** (PackedRow 6.4 KiB +
small reductions; collapse already no longer stages the fp32 row, see the comment in `collapse()`). So the ≤ 8 KB goal is already met by the
source; the 193 GB/s "live" number was most likely taken with the stale 20.7 KB object, so **re-measure after rebuilding the dual object**
before attributing it to the current kernel.

Occupancy caveat: the "3 WGs/CU" cap is *not* an LDS cap now. 512-thread WGs are 8 waves; 40 VGPR allows 6 waves/SIMD = 24 waves/CU = 3 WGs.
It also does not bind: the grid is only 48 + 56 = 104 WGs on 60 CUs (< 2 per CU). Dual is latency-bound (collapse ≈ 8 dependent global
round-trips, then 2 passes of weight streaming, then the fan-in tail), not occupancy-bound. So the changes target round trips:

1. **3-deep issue of weights** (`vj_w70_dual_lane.hiph`). `tb_row_lane` keeps one block of look-ahead (2 weight+scale pairs in flight).
   The new function has 3 pairs in flight before the first dot and issues blocks 4/5 as soon as registers free up. A 4-deep version spills at
   40 VGPR (5 spills), so 3 is the deepest legal setting. Accumulation order and operands are unchanged (blocks lane, +32, …, +128, from 0.f).
2. **DPP lane-0 tail** (`vj_w70_dpp.hiph`). `tb_half_sum` = 5 serial `ds_swizzle` round trips; only lane 0/32 is stored. xor-16 stays on
   `ds_swizzle` (it crosses a DPP row); xor 8/4/2/1 become `v_add_f32 … row_shl:8/4/2/1` (VALU, no LDS). 4 of 5 LDS round trips removed per pass.
3. **MUL32 3 → 0**: row·160 via `__umul24` (exact: rows < 1,792, so row·160 < 2^24; checked by `static_assert` in the oracle). Plain shifts
   are re-fused to `v_mul_lo_u32` by the optimiser, hence the 24-bit multiply.

## Focus 2 — sol_csa_woa 15,484 B → 10,372 B (LDS no longer the occupancy cap)
Cause: `sol_head` (10,360 B: e4m3/e8m0 LUTs, 4×256 float2 value stage, …) and `woa_tile` (5,120 B: q/scale/sum) were separate `__shared__`
objects in one kernel. They are never live at the same time in a WG: all of `sol_head`'s LDS reads finish before the existing
`__syncthreads()` that precedes the ticket logic, and `woa_tile` writes LDS only after that. Fix: `SolHeadLds` and `WoaLds` structs, one
`__shared__ union` in the kernel (`ticket` stays separate, 4 B). 10,372 B → 6 WGs/CU by LDS (65,536 / 10,752 allocated), matching the
6 waves/SIMD the 40-VGPR budget allows: **16 → 24 waves/CU (+50 %)**, and the compiler's "desired occupancy 6, final occupancy 4" warning is gone.
Layout detail that matters: structs are `alignas(16)` and `valid/alpha` are placed on 16-byte boundaries, otherwise `ds_write_b128`/`ds_read_b128`
degrade to `b64`/`b32` pairs. After that, the LDS instruction mix is identical to the baseline.

## Focus 2b — woa_tile latency (fused single-row tile only; the standalone `Pair` kernel is byte-for-byte unchanged)
* **Weight loads overlap the activation stage.** Old order per tile: x load → quantise → barrier → *then* weight loads (two dependent HBM
  round trips plus the ticket atomic). New: weight SRDs → x loads → weight loads → quantise (waits `vmcnt(5)/(4)`, i.e. x only) → barrier. One
  global round trip per tile disappears. Two details were needed to get this: both descriptors are materialised first (otherwise reusing one
  SGPR quad forces `s_waitcnt vmcnt(0)` between the groups), and the old `asm volatile` that pinned x in registers had to move out of the shared path.
* **DPP tail** as above (the tile ends in `half_sum_lane0(r0 + shfl_xor(r0,32))`).
* Rejected: a barrier that waits only `lgkmcnt(0)` (leaves weight loads in flight over `s_barrier`) — it saved a few hundred more cycles
  but turns the audit's `barrier_hazards` flag on (HAZ 0 → 1), which every earlier wave kept at 0, so I kept `__syncthreads()`.
* The `x4/wait` ratio is not meaningful for woa: the tile is two x4 weight loads + two u16 scale loads per lane and one wait group by design.

## Bit-exactness evidence (all offline)
1. **LDS union / reordering of loads**: pure storage and issue-order changes. `ophist.py` (opcode-histogram diff, old vs new object): every
   FP/VALU compute opcode count in `sol_csa` / `sol_csa_woa` is identical, and the LDS/DS instruction mix is identical; differences are address
   integer arithmetic and the DPP substitution only. Standalone `vj_ds41_raw_strip.hsaco` (`raw_woa`, `raw_wob`) compiles to an identical opcode histogram.
2. **Dual lane function**: `tests/test_w70_cpu.cpp` compares, over all 1,792 dual rows × 32 lanes × 6 data rounds (random W4 weights, f16 scales
   incl. denormals, random activation scales/sums) = 344,064 samples, `w70_dual_lane` against both `tb_row_lane<kW4A8>` (shipped) and legacy
   `sol_dual_lane`, **bitwise: 0 mismatches**. Negative control (swap two accumulation steps) → 56,409 mismatches, so the oracle is sensitive.
3. **DPP butterfly**: `dpp_tree_check.py` emulates both butterflies on a 64-lane wave in fp32 (200k trials: normal, wide-exponent, integer-valued,
   sparse inputs) and compares lane 0 and lane 32 bitwise: 0 mismatches. This relies on my model of `row_shl` (lane i ← lane i+n inside its
   16-lane row), which is the documented gfx9 DPP semantic; all lanes actually needed (0,1,3,7 → …) stay inside the row.
4. Not covered: the full kernels were not executed (no CPU replay of `collapse`/`sol_head`/`woa_tile` against the GPU object exists offline), so
   the 3 structural claims (union hazard, load reordering, DPP lane semantics) should be confirmed by the normal on-GPU parity gate before merge.

## Projected effect (static, NOT measured)
* csa_woa (1.90 ms/tok): +50 % resident waves and one fewer dependent global round trip per tile, on a kernel that is far from the HBM roofline
  (estimated a few MB of Wo_A weights per layer, i.e. a ~µs-scale HBM time against a tens-of-µs per-layer duration; layer count and byte totals are my estimates). Reasonable expectation 0.3–0.6 ms/tok saved; upper bound if it is purely latency-bound is higher,
  lower bound if the ticket/atomic chain dominates.
* dual (1.52 ms/tok): small, ~0.05–0.15 ms/tok (4 fewer LDS round trips ×2 passes, one more weight pair in flight). Its larger cost is the
  8-round-trip `collapse` prologue and the sol_mix Sinkhorn chain, which I did not change (bit-exact order, 40-VGPR cap).
* So the combined estimate is **~0.35–0.75 ms/tok**; the 0.6–1.0 ms target is reachable only at the upper end. Please measure.

## Not done / follow-ups
* `sol_chain` (0 B LDS, 34 VGPR, x4/wait 1.91) was read but not changed; it has 6 VGPR of headroom for a deeper issue and the same `tb_half_sum` tail.
* Dual `collapse` phase 1 uses only 256 of 512 threads and 5 serial fma-ordered loads; shortening it needs LDS or VGPRs the 40-VGPR/≤8 KB budget doesn't have.
* `sol_dual_bf16` and `sol_dual_chain` include `vj_ds41_sol_dual.hip`. I rebuilt both from the staged sources (`verify.sh`, not shipped): bf16 passes the strict gate
  (40 VGPR, 0 spills, 6,644 B) with the new schedule. The fused chain object **spills (2-3 VGPR) with the 3-deep issue and with the DPP/umul24 changes**, so those
  are compiled out under `VJ_SOL_DUAL_CHAIN` (it keeps `tb_row_lane` / `tb_half_sum`) and it then passes the gate unchanged (40 VGPR, 0 spills, 7,448 B).
* Re-run the stale-object check on the whole `build-gpu/hsaco` set (other objects may also predate their sources).
