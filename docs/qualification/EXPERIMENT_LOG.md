# Universal Engine Experiment & Change Ledger (`feat/universal-engine`)

Complete chronological record of every optimization, architectural change, bug fix, neutral experiment, and revert tried across all sessions on `feat/universal-engine` (through `2026-12-08`), together with measured results on `3× AMD Instinct MI50 32 GB` (`gfx906`, PCIe BAR0 P2P, `150 W` cap).

---

## 1. End-to-End Performance Progression (`TP=3`, `3× MI50 32 GB`)

| Milestone / Commit | Qwen4-35B-A3B Raw `M=1` | Qwen4-35B-A3B `pp512` | Qwen4-35B-A3B Spec Verify | Flint Q8_0 Raw `M=1` | Flint Q8_0 `pp512` | Parity / Health |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Initial Bring-Up (`c83be8f` / `6924f41`) | 8.0 tok/s (124.6 ms/tok) | ~8 tok/s (token-by-token) | — | 11.1 tok/s (89.9 ms/tok) | ~11 tok/s | 2/2 strict, 0 UE/DE |
| U1 Baseline Restore (`add18e8`) | 60.6 tok/s | — | — | — | — | verified |
| M1 Persistent Verify (`d0413cd`) | — | — | 48.0 tok/s (`K=2`, `M<=4`) | — | — | 2/2 identical |
| M2 Macro-Chunk Prefill (`3023254`) | — | 487.5 tok/s (`M=128`) | — | — | 709.0 tok/s | 2/2 identical |
| M3 Straight-Line Super-Kernels (`746b244`) | 75.2 tok/s | — | — | — | — | 2/2 identical |
| Proportional TP=3 Mixer Sharding (`fece587`) | 95.0 tok/s (-2.35 GiB VRAM) | — | — | — | — | verified |
| 81/81 Straight-Line + Head (`5a36810`) | 97.5 tok/s | — | — | — | — | 2/2 identical |
| Double-Buffered Grouped MoE Prefill (`bf9c7a4`) | — | — | — | — | **1,002.6 tok/s** (`M=512`) | verified |
| Barrier-Sense Fix (`b9b5ede`) | 86.4 tok/s (11.57 ms/tok)* | — | ~62 tok/s (16.1 ms/tok, `0.44` acc) | — | — | **3/3** identical (fixed 2/3 race) |
| 240-WG HC Norm + Fused AR/HcPost (`d762945`) | ~103 tok/s (9.12–9.16 ms GPU) | — | — | — | — | **3/3** identical |
| Hazard Closure (`5e64730`) | 102.8–103.7 tok/s (9.64–9.73 ms) | — | — | — | — | **3/3** identical |
| Rank 2: 8-Warp Norm + L2 Tile Flags (`95625cb`) | **104.1 tok/s** (9.60 ms wall / 9.18 ms GPU) | — | — | — | — | **4/4** identical |
| Unblock `M=2..12` Verify (`3a85096`) | 99.8 tok/s (10.0 ms/tok) | — | 30.7 tok/s (`K=4`/`M=5`, `0.08` acc)** | — | — | **4/4** identical |
| **`M>1` Verify Fixes + Sidecars 2/3 (`ad1fda6`)** | **99.6–104.1 tok/s** (9.60–10.04 ms) | **924.5 tok/s** (553.8 ms) | **64.6 tok/s** (`K=1`, `0.55` acc) / **52.0 tok/s** (`K=2`, `0.28` acc) | **73.1 tok/s** (13.69 ms/tok) | **1,002.6 tok/s** | **4/4** raw / **2/2** spec & pp512, **0 UE/CE/DE** |
| **Verify-Straight + X-Ray v3 Baseline (`e04320b`)** | — | — | **163.81 tok/s** (`K=1`, `M=2`, `12.11 ms/step` wall / `10.93 ms` GPU, `0.97` acc, `80/81` straight) | — | — | **0 UE/CE/DE**, `TMem 39–41 °C` |
| **Sub-10 ms Verify-Straight Sprint (`2026-12-08`)** | — | — | **167.04 tok/s** (`K=1`, `M=2`, `11.15 ms/step` wall / **`9.96 ms` GPU**, `0.88` acc; **`177.8 tok/s`** at matched `0.97` acc; **`10.90 ms/step`** uninstrumented `--sweep 4`, `81/81` straight) | — | — | **4/4** `--sweep` identical, **0 UE/CE/DE**, `TMem 38–41 °C` |

*\*Before `b9b5ede`, runs appeared ~15% faster (10.1 ms/tok) because a stale barrier sense caused skipped synchronization and 2/3 parity divergence.*
*\*\*Before `29dbddc`, `M>1` `TP=3` AllReduce/verify bugs (`T1/T2b/V2`) depressed `M=5` acceptance to `0.08`; fixing them raised `K=1` acceptance to `0.55`.*

---

## 2. Reverted, Neutral, or Ruled-Out Experiments (Do Not Repeat)

| Experiment | Where / When | Result | Verdict & Why |
| :--- | :--- | :--- | :--- |
| **ggml Q8_K activation rounding for IQ GEMVs** | Flash-Next parity investigation (2026-12-06) | Logits moved by `~0.02`, zero tokens changed | **REVERTED** — did not explain Flash-Next step-6 tie-break divergence. |
| **Emulating llama.cpp FP16 attention roundings** (Q8 q_nope/latent, FP16 query, FP16 Q8 scales) | Hy4 / Flash-Next parity investigation (2026-12-06) | Fixed synthetic `kpool-16` models, regressed `kpool-4` models | **REVERTED** — net regression across synthetic fixtures. |
| **1-tile AllReduce (`tile_rows = rows`)** | `f176ab1` -> `5de49c5` (2026-12-06) | Lost multi-WG parallelism and fence ordering | **REVERTED** in `5de49c5` — restored `tile_rows=256` 8-WG parallelism and `ar_post_flags` system fence. |
| **Removing `buffer_wbinvl1` from `grid_barrier`** | `514ce8e` (2026-12-06) | Stale L1D lines across workgroups on gfx906 | **REVERTED** in `514ce8e` — unconditional `buffer_wbinvl1` required for cached global loads after cross-WG writes. |
| **Split-policy / LM-head minimax sharding** | `b9b5ede` pass (2026-12-07) | Broke `test_universal_e2e` (64-row test head gave rank 2 an empty slice) and measured **neutral** on `ms/tok` (LM head is `<1%` of byte stream) | **REVERTED** (patches archived in `backup/levers/`); minimax algorithm kept in `shard::minimax_tiles` for general use. |
| **L2-bypass (`slc=1`) on activation / intra-GPU tile flags** | `ede0a9e` & `95625cb` (2026-12-07) | Forced intra-GPU flags and activations to round-trip HBM2 instead of L2 | **REMOVED** — switched intra-GPU activations and `tile_flags` to L2-coherent `glc=1, slc=0`. |
| **In-kernel L2 normalization inside `vj_gdn_tree_verify_kernel`** | `c8056b8` (2026-12-07) | Caused `32 B` private VGPR spill at the 64-VGPR gate | **SPLIT OUT** into separate `vj_gdn_tree_norm_kernel` (`28 VGPR`, `0 B` spill, `1,940 B` `.text`). |
| **16-lane slice split in `vj_gdn_tree_commit_kernel`** | `a6fe1f7` (2026-12-07) | Disagreed with sequential chain (`gdn_delta` Split-V wave64) on 56/56 paths by up to `1.79e-7` | **REWRITTEN** to Split-V wave64 + `fmaf` + `__expf` -> `0 ULP` memcmp-exact rollback, VGPR `60 -> 47`. |
| **`VEGAJET_EQ3_GDN_TREE=1` (as-wired today)** | `b9b5ede` / `f4bd5f9` (2026-12-07) | Measured **neutral** (`0.77–0.84 ms/tok` on 1-layer fixture, 2/2 identical); inert until conv-ring producer wiring completes | **KEPT DEFAULT-OFF** until full plan producer wiring is complete. |
| **Default-on `VEGAJET_MTP_K>=1` / `VEGAJET_EQ2_MOE_UNION=1`** | `ad1fda6` (2026-12-07) | `K=1` = `64.6 tok/s` (`0.55` accept), `K=2` = `52.0 tok/s` (`0.28` accept) vs `99.6–104.1 tok/s` raw `M=1` | **KEPT DEFAULT-OFF** — `M>1` verify step has `2.4×` overhead vs `M=1` straight-line super-kernel; requires verify super-kernel fusion to beat raw `M=1`. |
| **32-entry MoE deduplication table (`s_ueid[32]`) in `vj_vm_verify.hip`** | `3a85096` (2026-12-07) | Triggered fail-closed `verify_batch kernel status 4` on 256-expert `Qwen4-35B-A3B` at `M=5, k=8` (`>32` unique experts/layer) | **WIDENED** to `kMaxUnique = 128u` (`2.1 KiB` LDS, `0` extra VGPRs, `0 B` spill). |
| **Inline `nc == 1` Phase 3 specialization (`vj_vm_moe_tp_verify_straight`)** | X-Ray sprint (2026-12-08) | Raised inner-loop ISA MLP to `4.0` x4/wait (`129` insts), but regressed `moe.p23_topk_gu` `+0.054 ms` (`1.966 -> 2.020 ms`, 64/64 exact) | **REVERTED** — added `856 B` `.text` without relieving the 63-VGPR (4 waves/SIMD) occupancy wall. |
| **Fixed `VEGAJET_MTP_K=2` (`M=3`) with 1-step `blk.40` MTP head** | X-Ray sprint (2026-12-08) | `mean_accept` rose `0.88 -> 1.26` (`+20%` tok/step), but wall step jumped `11.38 -> 14.78 ms` (`+30%`: MoE P23 `+0.74 ms`, MTP `+0.49 ms`, rollback `+0.31 ms`), net `151.57 tok/s` (`-7.5%`) | **RULED OUT** — existing adaptive governor (`ema_accept >= 0.94` for `K=2`) is already Pareto-optimal for 1-step `blk.40`. |
| **Fixed `split_k = 1` in MoE Phase 3 (`vj_vm_moe_tp_verify_straight`)** | X-Ray sprint (2026-12-08) | Removed atomics/fence, but regressed `moe.p23_topk_gu` `+0.144 ms` (`1.947 -> 2.091 ms`, 64/64 exact) | **REPLACED** — `63/240` active WGs under-utilized CUs; replaced with atomic-free `split_k = 4` + 12-WG quant (`1.829–1.841 ms`). |
| **240-WG direct-to-LDS `quant_sub4_32_lds` in MoE Phase 4** | X-Ray sprint (2026-12-08) | Cut `moe.p23_topk_gu` to `1.822 ms`, but regressed `moe.p4_down` `+0.294 ms` (`0.783 -> 1.077 ms`, even with L1D caching) | **REPLACED** — 240 WGs redundantly quantizing `2,560` floats lost to 10–12 WGs quantizing once into compact `d->eq`/`d->es` + 12-WG barrier. |
| **`quant_q8_32_w4_sum` replacing `perm_sum_lds_w4`** | X-Ray sprint (2026-12-08) | Regressed `moe.p1_rtr_sh` `+0.106 ms` and `gdn.qkvz_conv_ba` `+0.094 ms` (64/64 exact after `sum << 3` fix) | **REVERTED** — `perm_sum_lds_w4`'s 1-iteration `v_dot4` across 256 threads is faster than 16 iterations of `warp32_sum`. |
| **2-way expert-`u` unroll in `moe.p4_down`** | X-Ray sprint (2026-12-08) | Regressed `moe.p4_down` `+0.050 ms` (`0.901 -> 0.951 ms`), added `1.9 KB` `.text`, caused 1 SGPR spill in non-W4 `prof` | **REVERTED** — kept only the `gemv_q8_verify_lds` 4-line back-to-back `mubuf_x4_nt` MLP fix (`-0.046 ms`). |

---

## 3. Root-Cause Bug Fixes & Hazards Closed

| Commit | Defect / Hazard | Root Cause | Fix & Verified Outcome |
| :--- | :--- | :--- | :--- |
| `b9b5ede` | **2/3 parity divergence & `8->4->7` spec oscillation** | `reset_sequence()` reset `bar_sense = 0`, matching the stale sense left by odd-barrier runs when zero-upload raced with the next dispatch | Prime barrier arena once (`RankState::bar_primed`), never re-zero; parity jumped `2/3 -> 3/3` (and later `4/4`). |
| `b9b5ede` | **Invisible SGPR spills** | MessagePack metadata parser ignored `.sgpr_spill_count`/`.vgpr_spill_count`; 7/9 kernels in `vj_universal_vm.hsaco` spilled 10–16 SGPRs into VGPR lanes | Hard-gated `max_sgpr_spills == 0` in `core/kfd_runtime.cpp` and `vj_hsaco_gate`; added `-disable-machine-licm` to both VM twins. |
| `c8056b8` | **Eq3 conv-ring layout mismatch** | Tree kernels indexed `[K-1][conv_dim]` while engine stored `[conv_dim][K-1]` oldest-first | Unified on engine layout + `node_bias` framing (`427/427` CPU oracle pass). |
| `ede0a9e` | **1/3 straight-line parity race & `slc=1` stalls** | Missing synchronization and `slc=1` bypassing L2 on activations | Fixed race, removed `slc=1` on activations -> clean `3/3` baseline. |
| `ca9101a` | **S1/V1/B1 RoPE RAW, S2 PLE WAR, S3/S4 LDS guards, Env Traps 1–2** | In-place RoPE/PLE hazards and missing LDS bounds guards | Closed all hazards offline + verified on rig. |
| `5e64730` | **S2/S5–S10/U1–U2/B2/AR hazards & TP=3 MoE slab determinism** | Same-launch dataflow & cross-rank MoE slab ordering hazards | Closed all hazards -> deterministic `3/3` parity at `9.64–9.73 ms/tok`. |
| `29dbddc` | **`T1` BAR0 flag aliasing** | Flat `[n][tiles]` u32 flag indexing packed adjacent tiles in the same 64-B PCIe cache line | Isolated to `[peer][tile & 63u] * 16u` (`kPeerFlagU32Stride = 1024u`, `ar_tiles <= 64u`). |
| `29dbddc` | **`T2b` `M>1` P2P RX buffer overrun** | `rx_b` sized for `M=1` (`2 * tp * d_model * 4`), risking overrun on `M>1` verify/prefill | Tracked `s.rx_bytes` (`kArGpuBytes` on P2P, `kArSlotBytes` fallback), capped `batch_M`, added fail-closed bounds checks. |
| `29dbddc` | **`T3` / `T4` epoch wrap & FP16 wire mismatch** | `< (1u << 29)` reset `st.epoch = 0` mid-stream; `verify_batch`/`prefill_chunk` unconditionally forced `kArFlagFp16Wire` | Monotonic `uint32_t` epoch (skipping only `0`); gated `kArFlagFp16Wire` on `opt_.cache_policy & 0x40000000u`. |
| `29dbddc` | **`V2` / `E1` verify dispatch overlap & `sm_ell` race** | `s.verify_dispatches` lacked `bd.barrier = true`; `vj_vm_spec_ops.hip` lacked `__syncthreads()` after `sm_ell[m]` writes | Added `bd.barrier = true` and `__syncthreads()` -> `K=1` acceptance jumped `0.08 -> 0.55`, `2/2` parity. |
| `2026-12-08` | **Silently disabled `fused_hc` on all 79 verify AllReduces** | `core/vm_engine.cpp` (`verify_batch`) clamped `bar_host[ai].tile_rows = max(2048u, ...)` while `ar_tile_hcpost_ss_verify_m` required `d.tile_rows == 256u`, forcing 2-WG unfused AR + HBM2 round-trip + extra barrier + separate `hc_post_ss_verify_m` | Changed clamp to `max(256u, ...)` (safe up to `M=8` within 64-tile `kPeerFlagU32Stride`) -> **`-0.37 ms/step`** GPU verify (`moe.p5_ar_hcpost` `-0.129 ms`, `gdn.hc_ffn_norm` `-0.114 ms`, `gqa.hc_ffn_norm` `-0.056 ms`). |
| `2026-12-08` | **Live `~358 µs` PLE bytecode fallback in `verify_batch`** | Single PLE+GDN layer fell back to `vj_vm_verify_gdn_block` (`80/81` straight) despite `vj_vm_ple_straight` existing for `M=1` | Added `PleVerifyDesc` + `vj_vm_ple_verify_straight` (`6,684 B`, `0 B` spill, isolated barrier block, LumoTree + `slot_mode` support) -> `81/81` straight (`82` dispatches), **`-0.25 ms/step`**. |

---

## 4. Detailed Chronological Commit Log (`dfedee6` .. `542483a`)

### Phase 0: Initial Bring-Up & Attach (`c83be8f` .. `7b74f74`, 2026-12-05–06)
- `c83be8f` / `6924f41`: First strict `TP=3` parity on Flint Q8_0 (`89.9 ms/tok`) and Qwen4-35B-A3B (`124.6–127 ms/tok`).
- `6c2cca9` / `f23ad30` / `6ea0457`: `hy_v4_flash` TP=3 numerics, `ArTile` operand length, `VJ_VM_TRACE`.
- `e4ed926`: Tensor-major parallel O_DIRECT attach (`Hy4` attach `220 s -> 88 s`) + `tools/greedy_parity.py`.
- `f078d4d`: Offline QA suite (`326/326` CPU tests).

### Phase 1: Batched Kernels, Prefill & Speculation Scaffolding (`dfedee6` .. `b1c5fc0`, 2026-12-06)
- `dfedee6` (B1/B2): EVICT MoE + W4A8 batched GEMM kernels, LumoTree state ring, single-load `--sweep`.
- `4fc2d14` (C1) & `3e127bf` (C2): Metadata-driven GLM-5.3-Flash / ERNIE-5.5-Flash / DeepSeek-V4.1-Flash adapters + automated offline RAZOR pruning (`tools/vegajet_prune.py`).
- `514ce8e` & `5fd9866`: Restored unconditional `buffer_wbinvl1` in `grid_barrier`; compact interval reuse in `vm_dataflow`.
- `8853422` (E2), `498048d` (E1), `c7317b9`, `df4dab1`: Producer-fused Q8 norms, device `ReduceArgmax`, zero-upload barrier sense, single bulk `prog_host` upload (host prep+download `0.35 ms/tok`).
- `60caca5` (F2): True `M=64` chunked multi-token prefill (`vj_vm_batch_ops.hsaco`, `7.6×` speedup, exact M=1 parity).
- `f176ab1` -> `5de49c5` -> `a30de9c` -> `e93cb19`: AR & GEMV tuning; restored 8-WG `tile_rows=256` + `ar_post_flags` system fence + atomic 3-card `ar_reduce_tile` + `gemv_q8` software pipelining.
- `b1c5fc0`: Live `M=K+1` batched speculative verify with `batch_argmax` and LumoTree rollback.

### Phase 2: U1–U5 & X1–X4 Kernel & Runtime Optimizations (`add18e8` .. `99cf071`, 2026-12-06–07)
- `add18e8` (U1): Restored `gemv_q8_experts` `60.6 tok/s` baseline, batched PLE, rank-0 `EmbeddedMtp` + FR-Spec shortlist & governor.
- `ee4865d` (U2): Branchless `gemv_q8`/`gemv_q4` + surgical range-aware L1D coherency.
- `fc14476` (U3): `32×64×32` padded LDS W8A8/W4A8 prefill GEMMs + inline EVICT 4×-reuse MoE dedup.
- `86bfa3e` (U4): Runtime relative-mass DEP + IQ2->Q4_DOT8 / Radix / DP=3 verified.
- `3ab508f` (U5): On-GPU HBM2 `kfd_memcpy_u32` LumoTree snapshot/restore (`0 B` PCIe bounce) + `M>=16` MoE dedup gate.
- `b6ad78d` (X1): 25 MHz `op_profile`, `hw_profile` TP=3 weights, sharded LM head, full-vocab Q8 `EmbeddedMtp` (`0.41 -> 0.69` accept) + 0-replay LumoTree.
- `7dd0a98` (X2), `15be182` (X3), `99cf071` (X4): 1-WG/row small-row GEMVs, 16-lane short-K `gemv_q8`, `32×64×32` LDS grouped MoE Q8/Q4 GEMMs, 4-tok `Bc=8` FP16 LDS FA2, `batch_values` cap raised to 512 MiB (`M=64`).

### Phase 3: Persistent Straight-Line Super-Kernels & Macro-Chunk Prefill (`d0413cd` .. `bf9c7a4`, 2026-12-07)
- `d0413cd` (M1): Persistent 81-dispatch `vj_vm_verify.hsaco` (`M=2..4`), `48.0 tok/s` spec K=2, `2/2` parity.
- `3023254` (M2): `32×64×32` LDS FP32 GEMM, `M=128` macro-chunks -> Flint `pp512` `709 tok/s`, Qwen4 `pp512` `486–487.5 tok/s`.
- `75e7c1e` (M3 bytecode): Fused `HcActScale+Q8` into `GemvQ8Dp4a` LDS prologue (`-80 ops/-80 barriers/-80 L1D wipes`).
- `32d3502` (M4) & `0368e71`: Registered `qwen35`, `glm5-next`, `ernie5_5` aliases (`17/17` ctests PASS); persisted Engine Constitution.
- `6db1225` & `746b244`: ISA-gated straight-line persistent super-kernels (`vj_vm_straight.hsaco`) -> `75.2 tok/s` raw M=1, `2/2` parity.
- `fece587`: Proportional TP=3 GDN+GQA mixer sharding + LDS-cached GEMV -> **`95.0 tok/s`** raw M=1 (`-2.35 GiB` VRAM).
- `5a36810`: `81/81` straight-line with `vj_vm_head_straight` + fence-free `bar_glc` + 8-row K/V -> **`97.5 tok/s`** steady-state, `2/2` parity.
- `bf9c7a4`: Double-buffered K-major `32×64` grouped MoE + `M=512` chunks -> Flint `pp512` **`1,002.6 tok/s`**.

### Phase 4: Eq1/Eq3 Gates, Barrier Demolition, Verify Unblock & Sidecar Consolidation (`b9b5ede` .. `542483a`, 2026-12-07)
- `b9b5ede` .. `a6fe1f7`: SGPR spill gate (`0` spills), deterministic `bar_primed` barrier sense (`3/3` parity), `tools/check_eq1_eq3_gates.sh`, minimax splitter, Eq3 GDN tree kernels (`vj_vm_spec_ops.hip`, engine conv-ring layout, separate `vj_gdn_tree_norm_kernel`, Split-V wave64 Mode B commit -> 0 ULP).
- `ede0a9e` & `8acb071`: Killed 1/3 parity race, removed `slc=1` on activations, lossless load-time RMSNorm diagonal absorption + Q8_1 scalar collapse (`3/3` parity).
- `d762945`: 240-WG `hc_norm_q8_240wg`, fused AR+HcPost+ss, GDN/GQA producer-consumer fusions (`614 -> 494 bar_glc/tok`, `9.12–9.16 ms` GPU, `3/3` parity).
- `765bffd`: 8-byte BAR0 tropical argmax semiring for sharded LM + EmbeddedMtp head.
- `ca9101a` & `5e64730`: Closed `S1–S10`, `V1`, `B1–B2`, `U1–U2`, `AR` hazards and TP=3 MoE slab determinism (`9.64–9.73 ms/tok` wall).
- `f4bd5f9`: Wired `VjGdnTree` norm/verify/commit + `kMaxVerifySnap=7`.
- `2e76749`: Replaced tile-local `bar_glc` barriers with `sbar_va` producer-consumer tile flags (`slots 2..9`, monotonic `tok_ep`).
- `95625cb`: 8-warp `hc_norm_q8_240wg`, producer-fused `hc_up_reduce_q8`/`HcPost`, L2-coherent (`glc=1, slc=0`) intra-GPU tile flags -> **`104.1 tok/s`** warm raw M=1 (`9.60 ms/tok` wall, `9.18–9.23 ms/tok` GPU, `4/4` parity).
- `3a85096`: Unblocked `M=2..12` speculative verify (`vj_vm_verify.hip`, `kMaxVerifySnap=11`, `kMaxM=12`, 4-token/4-hit scalar tiling, `kMaxUnique=128`, `0 B` spill, `<=64` VGPR).
- `29dbddc`: Fixed `M>1` `TP=3` verify & AllReduce defects (`T1`, `T2b`, `T3`, `T4`, `V2`, `E1`).
- `ad1fda6`: Consolidated Sidecar 2 (`vj_moe_eq2.hsaco`, `eq2_moe_dispatch`/`eq2_moe_union`, lossless `VJ_IQ_PACKED` ranking) & Sidecar 3 (`vj_prefill_w4a8.hsaco`, `vj_prefill_seq.hsaco`, `plan_prefill_dual_splitk`) -> verified `TP=3` scorecard (`99.6–104.1 tok/s` raw M=1, `924.5 tok/s` `pp512`, `64.6 tok/s` `K=1` at `0.55` accept, `52.0 tok/s` `K=2` at `0.28` accept, `73.1 tok/s` Flint Q8_0, `0 UE/CE/DE`).
- `542483a`: Locked all active documentation (`README.md`, `STATUS.md`, `SCORECARD_TP3.md`, `NOTES_v0.2.0.md`, `CHANGELOG.md`, `HANDOFF_2026-12-06.md`) to verified `ad1fda6` numbers.

### Phase 5: Decode X-Ray v3 Guided Sub-10 ms Verify-Straight Optimization Campaign (`e04320b` .. `2026-12-08`)

All runs executed on `3× AMD Instinct MI50 32 GB` (`TP=3`, `Qwen4-35B-A3B-UD-Q4_K_XL`, `VEGAJET_DENSE_W4=1`, `VEGAJET_FR_SPEC_ROWS=2048`, serialized via `tools/rig_queue.sh --rig`), `0 UE / 0 CE / 0 DE`, `TMem 38–45 °C`.

#### Complete Query & Benchmark Ledger (`2026-12-08`)

| # | Run / Experiment | Command / Mode | Wall Step | GPU Verify | Bar Wait | Throughput / Notes | Parity vs Prev | Outcome |
|---:|:---|:---|---:|---:|---:|---:|:---|:---|
| 1 | `BASE_2048` (`e04320b`) | `vj_xray.py run -n 64 --tp 3` | `12.11 ms` | `10.93 ms` | `1.47 ms` | `163.81 tok/s` (`acc=0.97`, `80/81` straight) | baseline | Baseline |
| 2 | `BASE_2048` uninstrumented | `--sweep 3 -n 64 --tp 3` | `11.71 ms` | — | — | `480.2 ms` / 41 steps (`acc=0.54`, `3/3` identical) | baseline | Baseline |
| 3 | `FUSED_AR_256` (`tile_rows=256u`) | `--sweep 3 -n 64 --tp 3` | `11.30 ms` | — | — | `474.8 ms` / 42 steps (`acc=0.50`, `3/3` identical, `-0.41 ms/step`) | 1-ULP `ss` order | **KEPT** |
| 4 | `FUSED_AR_256` (`tile_rows=256u`) | `vj_xray.py run -n 64 --tp 3` | `11.74 ms` | `10.56 ms` | `1.37 ms` | `157.54 tok/s` (`acc=0.94`, **`-0.37 ms/step`** GPU) | tok 41 (1-ULP `ss`) | **KEPT** |
| 5 | `+ STRAIGHT_PLE` (`81/81` straight) | `vj_xray.py run -n 64 --tp 3` | `11.49 ms` | `10.31 ms` | `1.39 ms` | `162.56 tok/s` (`acc=0.88`, **`-0.25 ms/step`** GPU, `6,684 B` `.text`) | tok 57 (1-ULP) | **KEPT** |
| 6 | `+ P4_BAR_REMOVAL` (`fo` alias removed) | `vj_xray.py run -n 64 --tp 3` | `11.38 ms` | `10.16 ms` | `1.28 ms` | `163.86 tok/s` (`acc=0.88`, `moe.p4_down` **`-0.133 ms`**, **`-0.15 ms`** GPU) | **64/64 EXACT** | **KEPT** |
| 7 | `+ BF16_RTR + SH_4ROW` | `vj_xray.py run -n 64 --tp 3` | `11.52 ms` | `10.22 ms` | `1.35 ms` | `162.06 tok/s` (`-41.94 MB/step`, `moe.p1_rtr_sh` `-0.017 ms`, `64%` bar wait) | **64/64 EXACT** | **KEPT** (fixed WG order in #14) |
| 8 | `+ NC1_SPEC` (`bj==1` inline fast path) | `vj_xray.py run -n 64 --tp 3` | `11.48 ms` | `10.32 ms` | `1.36 ms` | `162.81 tok/s` (ISA MLP `4.0`, `moe.p23_topk_gu` `+0.054 ms`) | **64/64 EXACT** | **REVERTED** |
| 9 | `MTP_K=2` (`M=3`) test | `vj_xray.py run --mtp-k 2 -n 64` | `14.78 ms` | `12.55 ms` | `1.64 ms` | `151.57 tok/s` (`acc=1.26`, `+20%` tok/step vs `+30%` wall) | tok 52 | **RULED OUT** |
| 10 | `SPLIT_K=1` (zero atomics/fence) | `vj_xray.py run -n 64 --tp 3` | `11.40 ms` | `10.19 ms` | `1.26 ms` | `163.53 tok/s` (`moe.p23_topk_gu` `+0.144 ms`, `63/240` WGs) | **64/64 EXACT** | **REPLACED** |
| 11 | `P3_ATOMICFREE` (240-WG `glc` quant) | `vj_xray.py run -n 64 --tp 3` | `11.48 ms` | `10.30 ms` | `1.37 ms` | `162.78 tok/s` (`moe.p23` `-0.096 ms`, `moe.p4` `+0.308 ms`) | **64/64 EXACT** | **REPLACED** |
| 12 | `P3_ATOMICFREE_L1D` (240-WG L1D quant) | `vj_xray.py run -n 64 --tp 3` | `11.44 ms` | `10.24 ms` | `1.33 ms` | `159.29 tok/s` (`moe.p23` `-0.125 ms`, `moe.p4` `+0.294 ms`) | tok 60 (`1/7`) | **REPLACED** |
| 13 | **`P3_12WG`** (atomic-free `split_k=4` + 12-WG quant) | `vj_xray.py run -n 64 --tp 3` | `11.21 ms` | `10.07 ms` | `1.37 ms` | **`166.74 tok/s`** (`moe.p23` **`-0.118 ms`**, `0` P3 atomics/fences) | **64/64 EXACT** | **KEPT** |
| 14 | `W4_SUM` (`quant_q8_32_w4_sum`) | `vj_xray.py run -n 64 --tp 3` | `11.61 ms` | `10.44 ms` | `1.48 ms` | `160.88 tok/s` (`moe.p1` `+0.106 ms`, `gdn.qkvz` `+0.094 ms`) | **64/64 EXACT** | **REVERTED** |
| 15 | **`SH_FIRST`** (shared-expert `wg 0..sh_tiles-1` + L1D `fcur`) | `vj_xray.py run -n 64 --tp 3` | `11.21 ms` | `10.04 ms` | **`0.85 ms`** | **`166.86 tok/s`** (`moe.p1` `-0.068 ms`, `moe.p5` `-0.082 ms`, `bar_wait` **`-0.53 ms`**) | **64/64 EXACT** | **KEPT** |
| 16 | `MLP2` (`p4_down` 2-way `u` + `gemv_q8_verify_lds` MLP) | `vj_xray.py run -n 64 --tp 3` | `11.30 ms` | `10.08 ms` | `0.87 ms` | `169.30 tok/s` (`gemv_lds` `-0.046 ms` won; `p4_down` `+0.050 ms` + 1 SGPR spill) | tok 57 | **SPLIT** (kept `gemv_lds`) |
| 17 | **`FINAL`** (all kept wins, `p4_down` unroll reverted) | `vj_xray.py run -n 64 --tp 3` | **`11.15 ms`** | **`9.96 ms`** | **`0.85 ms`** | **`167.04 tok/s`** (`97.5 GB/s`, **`-0.97 ms` GPU** vs `e04320b`) | 64/64 clean | **KEPT** |
| 18 | **`FINAL` uninstrumented** | `--sweep 4 -n 128 --tp 3` | **`10.90 ms`** | — | — | `850.3 ms` / 78 steps (`acc=0.61`, **`4/4` identical**, `-0.81 ms/step` vs #2) | **4/4 IDENTICAL** | **VERIFIED** |

#### Kept Code Changes (`2026-12-08`)
- `core/vm_engine.cpp`: Fixed `verify_batch` `tile_rows` clamp (`2048u -> 256u`); added `vj_vm_ple_verify_straight` lowering & dispatch expansion (`verify_disp_li` / `verify_disp_kind`); added load-time bit-exact BF16 router auto-packing (`0x00400000u`, opt-out via `VEGAJET_NO_ROUTER_BF16=1`).
- `core/vm_engine.hpp`: Added `ple_straight` to `VerifyKernels` and `verify_disp_li` / `verify_disp_kind` to `RankState`.
- `ops/kernels/vj_vm_straight_desc.hpp`: Added POD `PleVerifyDesc`.
- `ops/kernels/vj_vm_verify_straight.hip`: Added `vj_vm_ple_verify_straight`; removed Phase 4 `fo` alias & 240-WG barrier; added BF16 router unpack, 4-row/WG shared-expert widening, L1D-cached `fcur`, and shared-expert-first WG scheduling; replaced Phase 3 atomic/`__threadfence()` handoff with atomic-free `split_k = 4` + 10–12 WG `quant_sub4_32`; reordered `mubuf_x4_nt` loads before `xor8_w4` in `gemv_q8_verify_lds`.
- `ops/kernels/hsaco_gates.txt`: Registered `vj_vm_ple_verify_straight tiled`.

## Native 15 — IQ fixture and pair eligibility

Parent `b7bbd4258915d469f99878ef4d7353e9337ab81b`, raw M=1, TP3, three MI50s at 200 W each. Artifact names below are relative to the campaign evidence directory.

- **N12 — reproduced harness failure, not a kernel rejection.** The original selector returned no exact filter for all six IQ fixtures (`N12-red.log`). A 32-expert fixture cannot represent a 512-expert pool. The revised selector-only control and integrated arm each passed one unfiltered six-case run and eight individual runs (`n12-cert.log`, `n12-cert/*/validated.json`). The two opt-in 512-expert geometries each matched exactly one live descriptor on both arms: type 16 with shared input (stride 0) and type 22 with split input (stride 2048 bytes), `hy4-v1-xray/xray.json`. Expert IDs and bytes are synthetic. Require an independent production comparison before claiming a workload gain.
- **N09a/N03 — blocked before measurement.** The Hy4 trace has 41 adjacent type-16 pairs per sampled rank-step, not 738 distinct opportunities (`hy4-xray/xray_raw.jsonl`). Matching shape and adjacency do not establish safe fusion (`N09-opus.json`). Reconsider only after proving matching bound row pieces, per-plane extents, shared activation and ordered IDs, disjoint outputs and fallback for empty or incompatible ranks. Then validate both outputs against standalone launches. No fused timing was collected.
- **Infrastructure v1 — Qwen4 variation, not a speed result.** A separate candidate run was 1.358% slower than the original control. Cold parent/candidate/parent with identical raw prompt and three bursts per arm returned 8.831 / 8.855 / 8.992 ms per token (`qwen-v1-flanks/validated.json`); all 48 IDs matched the parent in every burst. The candidate fell between the controls. Do not infer either a repeatable regression or a gain. Repeat the matched comparison if the execution path or inputs change.

### Native 15 continuation — qualification boundaries

- **N13 — lost selector, not a slow kernel.** On `cdf8829`, the inner autotune judge dropped the exact IQ2_S split selector (16 selections, 512 experts, 1536 rows, 512 columns, 2048-byte activation stride). The ordinary judge retained it. `3a69781` forwards the argument; `N13-red.log` reproduced the omission, `N13-green.log` passed all three focused tests, and `N13-python.log` passed 187 tests. No IQ integer tuning knob exists at this revision. Only sweep a supported knob with matching, positive parent and candidate metrics; do not use the family median.
- **N01/N02 — diagnostic, not a speedup.** A temporary host-only X-Ray sidecar on `cdf8829` bracketed the original IQ kernels with device timestamps. On the strict Hy4 raw TP3 control, six positions matched the two 512-expert geometries. Summing the slowest rank per launch and taking the median after the first sample gave 10.367 ms for 82 type-16 launches and 7.352 ms for 41 type-22 launches (`iq-diagnostic/validated.json`). Empty brackets measured 0.181 and 0.113 ms respectively. These include dispatch gaps; they are not time attributable to the decoder alone. Test siblings separately on unchanged inputs.
- **N12b — reduction-order control.** The CPU probe found 265 of 296 rows differed under serial summation. The lane-ordered FMA and XOR reduction matched all 296 (`N12b-confirm.log`). At `71a1273`, two standalone type-16 dispatches in one submission passed both output checks and ID controls on the synthetic shared-input fixture (`pair-device/validated.json`, 255.945 µs). This measures neither fusion nor a production pair. Require independent input provenance and matched two-output measurements before selecting any paired implementation.
- **N01 — scale scheduling rejected.** Against `3a69781` on the 512-expert type-22 split fixture, moving scale arithmetic after grid issue passed ISA reassessment (`N01-isa-reassessment.log`). The initial 179.034 µs (`3dc550be504f4404ab502ee478b99e12`) became 179.744 µs on repeat versus the cached 181.073 µs control, below the required 1% reduction (`afc0f98c40184daf9594d82be3e35adf`). No Tier 3 result. Test an earlier sign-plane load separately rather than repeating this source reorder.
- **N02 — paired-lane grid lookup.** Sibling `de8cc05` against `3a69781` used a full IQ16 grid read per lane pair and DPP exchange. Hy4 raw M=1 TP3 measured 70.5535 / 69.3942 / 70.5640 ms per emitted token (parent / candidate / parent, `3958095de51a48c6bc350dd93bfcbd0d`). Each arm loaded the model once and ran three bursts (`rig-y5z2k5nf/*-sweep.stderr`); all 43 IDs matched. This was not a cold page-cache test. Qwen matched all 48 IDs but was slightly slower at 8.8406 / 8.8833 / 8.8094 ms (`N02-qwen/validated.json`). Recheck both workloads on the combined revision; do not add independent trial gains.
- **N03 — structural eligibility, not fusion.** The original device attempt faulted before inference and is quarantined. No root cause is established. The diagnostic based on `68d963a` matched all 43 Hy4 raw TP3 IDs. All 42 ordinary steps had 41 non-overlapping pairs per rank (123 rank pairs, 41 common groups) and three host submits (`N03-v3-diagnostic/run_stderr.txt`). Combining device records within a batch would not remove a host submit. Require evidence of exposed latency before changing the kernel.
- **N04 — retain 240 groups.** The original run is quarantined because of page faults despite zero exit. Under the revised Dec 12 recovery policy, the queued `68d963a` smoke test passed before the rerun. All 64 fresh diagnostic runs passed oracle and guard checks without new faults in the captured kernel journal (`N04-grid-68/*/operator.kernel.log`, `recovery68-kernel.log`). The paired reduction is 100 × (1 − latency128 / latency240): −54.80% on the 512-expert IQ16 shape and −59.72% on IQ22. Neither ragged control cleared the threshold (`N04-results-68.jsonl`). Revisit only with different measured geometry or work distribution. These are not occupancy measurements.
- **N06 — independent halves rejected.** At `071db78`, CPU replay of the traced MLA arithmetic with FP16 cache and constant scores failed bit parity in six of seven split cases, including lengths 3 and 4096 (`N06-device-order-cpu.log`). Only revisit staging that preserves the recurrence order.
- **N07 — short-history change deferred.** The diagnostic based on `071db78` logged 43 Hy4 TP3 decode calls with histories of 5–47 tokens (`N07-diagnostic/run_stderr.txt`, fields `history`, `reverse_us`, `reverse_minor`, `reverse_major`, `gather_minor`). Reversal including instrumentation took 0.71 µs median and 1.24 µs maximum, with no thread faults in that stage. Gather recorded 2,014 minor faults. Synthetic checks covered IDs and masks at `68d963a` (`N07-68-replay.log`) and row bytes at `2415f42` (`N07-long.log`). Only revisit if measured warm long-history reversal cost is material; never truncate shared history.
