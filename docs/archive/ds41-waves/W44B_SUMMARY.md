# W44B — TP=3 Engram KV shard + fused raw non-core tail

Offline-only work: no GPU, `/dev/kfd`, `gpuq`, or `rocprof` access was used. The Card-0 benchmark is provided for coordinator qualification under the rig queue; no live throughput or silicon parity claim is made here.

## 1. New opt-in gate: `VJ_DS41_SHARD_ENGRAM_AND_TAIL=1` (default OFF)

`Ds41Toggles` gained `shard_engram_and_tail` + `tail_fuse` (`core/vm_lower_ds41.hpp`).
`ds41_toggles_from_env()` only arms them on explicit truthy spellings (`1/on/true/yes`; unset/0/off/false/no stay off).
When armed it is an umbrella over the existing TP=3 Engram output-row shard (`VJ_DS41_SHARD_ENGRAM_KV=1` behavior, still independently selectable) and the fused raw M=1 non-core tail. With the flag unset, the lowered plan and engine binding are byte-for-byte the old path (focused regressions below confirm `test_ds41_aql_fences` stays at 616 launches and `test_ds41_engram_kv_shard` passes).

The tail fusion is shape-gated to the raw backbone geometry (Recipe D-style W4A4 indexer q_b, hidden/compressor/indexer dimensions fitting the fused Split-K + 64-WG schedules) and disabled for DSpark, fast prefill, and configured verify (`VEGAJET_DS41_VERIFY`).

## 2. Engram KV TP=3 sharding audit

The existing row split is used unchanged (`ops/kernels/vj_ds41_engram_gather.hpp`):
- 32-row-quantised output-row partition of `[5 * 5120] = 25,600` rows at TP=3 gives **8,544 / 8,512 / 8,544** rows per rank (`cut`: 0 / 8,544 / 17,056 / 25,600; padded wire stride 8,544).
- Per-layer `engram_kv.weight` rank image drops from **255,590,400 B** (Q8 L14 167,116,800 B + W4A8 L1 88,473,600 B) to **85,303,296 / 84,983,808 / 85,303,296 B** per rank, saving **170,287,104 / 170,606,592 / 170,287,104 B/rank** (~170 MiB/rank).
- **Zero extra summing AllReduces.** Each sharded `engram_kv` GEMV is followed by the existing `vj_ds41_engram_gather` BAR0 collective (1 per Engram layer = 2 total), which pushes exact FP32 bits into the peer mailbox bank `(epoch & 1)` and copies the other shards into the local full `[5 * 5120]` vector. No reduction or FP16 rounding is introduced; the nonlinear `engram` gate sees the exact full key/value vector. Plan-level ArTile audit in `test_ds41_engram_shard_tail_cpu` asserts `on_ar == off_ar + 2` and that the two added collectives are the two `engram_kv_gather` launches; every other AllReduce is unchanged.
- CPU bit-exact parity covers W4A4, W4A8, and Q8 images: full GEMV + gate equals per-rank row-slice GEMV + two-epoch FP32 mailbox gather + gate bit-for-bit, with a corrupted-slice negative control.
- Decision/protocol producing replicated weights (`attn_comp_*`, `indexer.*`, `attn_kv`, `attn_q_a`, `hc_*`, router, etc.) stay replicated: sharding them would require additional gather collectives before scoring/selection and is intentionally outside this lossless two-layer shard.

## 3. Fused raw non-core tail

New code object: `ops/kernels/vj_ds41_tail_fused.hip` → `vj_ds41_tail_fused.hsaco` (ABI in `ops/kernels/vj_ds41_tail_abi.hpp`; registered in `cmake/hsaco_manifest.cmake`, `ops/kernels/hsaco_gates.txt`, `scripts/ds41_abi_check.py`; loaded only when the umbrella flag is on).

Two kernels replace the standalone non-core side tail:

1. `vj_ds41_idx_front_fused` (≤360 persistent 256-thread WGs):
   - One heterogeneous launch runs `indexer.attn_q_b` full-row W4A4 tiles (exact `vj_ds41_trunk_gemv_b` row math), plus `indexer.proj`, `attn_comp_kv`, and optional `attn_comp_gate` Q8 Split-K tasks (exact `vj_ds41_trunk_gemv_sk` chunk/partial order) with a fixed disjoint partition of the existing 64 KB Split-K scratch. The `IdxFrontArgs` descriptor is uploaded once at bind (not sequence-zeroed) to keep the by-value kernarg at 8 B and the kernel at zero spills.

2. `vj_ds41_idx_tail_fused` (64 WGs of 256 when index phase is present, else 1 WG):
   - On pool layers WG0 sequentially runs `pool -> Q8 quant -> indexer.attn_k (one WG, exact trunk_gemv_b Q8 row math) -> k_norm RMS -> RoPE -> fp4(mode0 ikey) -> RoPE(cln) -> fp4(mode1 cmp)`; all dependent tiny launches disappear.
   - A monotonic 128 B grid barrier scratch (counter + generation, no host epoch patch, acquired with `__threadfence` / `__threadfence_system`) is followed by `fp4(iq) -> idx_score -> idx_select_fast` over 64 persistent WGs (cached-key fast select replaced with recomputed keys to keep LDS at 10,256 B and force the 6-WG/CU 40-VGPR budget).
   - Every phase reuses the byte-exact arithmetic of the unfused kernels (one WG GEMV row math, RMS wave order, RoPE, fp4 block quantisers, device score reduction order, select_fast four-pass radix). CPU replay mirrors the existing CPU references bit-for-bit.

The fused front/tail launches carry ordinary annotated plan phases (roles/io) so the flow analyser, `analyze_ds41`, the MockBackend binder, and AOT weight loading stay consistent. The engine binds the new tags (`kTagCsaIndexFront`, `kTagCsaIndexTail`), allocates the per-layer pool/cmp/ikey/sel/cmask state, patches `pos` (kind 0), `n` (kind 1), and `ikey`/`cmp` row pointers (kind 3), and ships a dedicated tail barrier scratch region. `audit_trunk_gemv_b` now accounts the fused front/tail GEMV roles too so the replicated-weight audit stays complete.

### Launch collapse

For the 40-layer zero-VM-block fixture (`test_ds41_engram_shard_tail_cpu`):
- OFF: **638** launches; ON: **584** launches → **−54** net (old side tail **72** standalone launches collapse to **16** fused launches = −56, plus the 2 Engram gathers from sharding).
- The non-core tail set (old side 72 + 2 `vj_ds41_engram` = **74** launches) becomes **16 fused side launches + 2 engram gate + 2 engram gather = 20 launches** (22 if the 2 sharded `engram_kv` GEMVs are counted), i.e. **≤ 25** target met.
- On the live 397-launch raw plan with the same tail structure, this predicts **397 → 343** launches/token (the two added gathers are the only new collectives).

## 4. Gates and evidence

- `vj_ds41_tail_fused.hsaco` built by `build_w44b_gpu` with the CMake gate:
  - `vj_ds41_idx_front_fused`: 40 VGPR, 64 SGPR, 0 spill, 10,256 B LDS, 3,216 B text, `s_bfe_i64=0`.
  - `vj_ds41_idx_tail_fused`: 40 VGPR, 76 SGPR, 0 spill, 10,256 B LDS, 22,640 B text, `s_bfe_i64=0`.
  - `python3 tools/vj_strict_gate.py --max-vgpr 40 --src ops/kernels/vj_ds41_tail_fused.hip <hsaco>` → PASS.
  - `python3 tools/vj_strict_gate.py --max-vgpr 40 --audit --src ops/kernels/vj_ds41_tail_fused.hip <hsaco>` → DRAIN OK, HAZ 0 (advisory `low_x4_per_wait` flags 0.62/0.11 only).
  - Explicit kernarg ends 8 B (`front`) and 272 B (`tail`) verified with `llvm-readelf`.
- CPU tests in `build_w44b` (CPU release, `MAKEFLAGS=-j2`):
  - `test_ds41_engram_shard_tail_cpu` PASS (env default/off, plan delta + shard + BAR0 audit, TP3 Engram bit-exact W4A4/W4A8/Q8, front fused bit-exact vs `trunk_gemv_b`/`trunk_gemv_sk`, combined pool/index tail bit-exact vs unfused CPU chain across positions/completions/mask build+use, and pure-index lane).
  - Also passed: `test_ds41_engram_kv_shard`, `test_ds41_csa_dispatch`, `test_ds41_aql_fences` (616 launches unchanged), `test_ds41_hc_mega_v2`, `test_ds41_hc_mega_dry_run`, `test_ds41_attn_chain_bound`, `test_ds41_fast_misc_cpu`, `test_vm_ds41_dispatch`.
  - Offline `MockBackend` binder probe with the W4A4 indexer fixture confirmed `BIND OK` for the new tags (front/tail launches bound and packetized).
- `bash tools/privacy_audit.sh` → PASS.

## 5. Card-0 microbench

`tools/vj_bench_raw_tail.cpp` (target `vj_bench_raw_tail`, built in a GPU build; run only under the rig queue on leased Card 0):
- 8 non-aliasing layer images rotate **~69.6 MB** of weight images and **>50 MB** of index-key/compressed state, defeating MI50's 8 MB L2.
- Baseline per layer: 4 front GEMV launches + 11 unfused tail launches = **15** launches. Fused: `vj_ds41_idx_front_fused` + `vj_ds41_idx_tail_fused` = **2** launches.
- Verifies bit-exact parity of every front output and every tail output/mutable state (`y_*`, `lat`, `pool`, `clq/cls`, `ik/ikn`, `iqf`, `score`, `sel`, `ikey`, `cmp`) before timing.
- Timing uses Card-0 events with a 500 ms budget per arm (4 arms ≈ 2 s total) and exits non-zero if parity fails or the fused arm is less than **2.0×** faster than baseline.

## 6. Coordinator qualification

1. Build in the normal GPU tree and run `vj_bench_raw_tail <hsaco-dir>` on leased Card 0 first.
2. Run raw M=1 TP=3 A/B with `VJ_DS41_SHARD_ENGRAM_AND_TAIL=1` vs baseline (default OFF), checking token parity, trunk_audit sharded Engram rows, launch count (~343 vs 397), BAR0 record count (only +2 Engram gathers), RAS/status and cold VRAM footprint.
3. If live parity fails, clear the env var; the OFF path is unchanged.
