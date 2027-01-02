# W87 DS41 M=12 fused verify lane result

Worktree: `/srv/dev-bulk/vj-ds41-swarm/w87_ds_m12_fused`
Reference repo at verification time: `/srv/dev-bulk/vj-ds41-swarm/repo` HEAD `6213e41`
(`w88: merge fused M=12 verify (956->643 pkts, short_idx fix) + Sonnet LDS woa_v3`).
The task started on tag `golden-ds41-handoff` = `57fc767`; the live coordinator advanced while
this lane ran, and live HEAD `6213e41` now contains the byte-identical 12-file delta produced by
this lane (verified against `lane.rebased-12e8888.patch` with
`git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --reverse --check` -> rc 0, live repo untouched).
Therefore:
* `lane.patch` is the residual non-empty patch on current live HEAD (adds
  `docs/w87_ds41_m12_verify.md`) and is verified with the exact requested command
  `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check` -> **rc 0** (it also applies cleanly to
  `golden-ds41-handoff`).
* `lane.golden-57fc767.patch` is the complete 12-file code delta against the task baseline
  `golden-ds41-handoff`; verified against a clean `57fc767` worktree with `git apply --check` -> rc 0.
* `lane.rebased-12e8888.patch` is the merged 12-file delta against the immediately preceding live
  commit `12e8888`, retained for provenance (reverse-check on live HEAD = rc 0).

Fixture for packet/dispatch/MRI accounting: `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d`,
TP=3, 40 layers, `test_ds41_verify_m12_packets_cpu`.

## 1. Dispatch / upload-byte breakdown (fixed, exact)

All counts are rank-0 packets for one verify step at `pos=106` unless marked split (`pos=130`
or `pos=118` in the MTP-focused run). The `VJ_DS41_PACK_TEST_MTP=1` mode in the packet test
exercises the DSpark/MTP pack overlay (`bo.mtp="all"`, `VJ_DS41_DSPARK=1`) that produced the
reported 956/1,032-launch fallback.

| scenario | M6 before | M6 after | M12 before | M12 after | M12 - M6 after |
|---|---:|---:|---:|---:|---:|
| base pack, pos=106 | 613 | 613 | 704 | **625** | **+12** |
| DSpark/MTP pack, pos=106 | 631 | 631 | **956** | **643** | **+12** |
| DSpark/MTP pack, split pos=130/118 | 671 | 671 | **1032** | **683** | **+12** |

* Live-reported `956..1032` launches (`46.4..48.7 ms`, `upload_bytes=4.72 MB`) are eliminated:
  measured offline DSpark M=12 is **643** at pos=106 and **683** at split/inner-cut, i.e.
  **< 700**, and the M=12 vs M=6 delta is exactly the `2 * M` Engram shard gather packets
  (`24` vs `12`): every one of the 40 target layers now has identical packet count at M=6 and M=12.
* `test_ds41_verify_m12_packets_cpu` asserts the new totals and per-symbol counts for both
  base pack and optional DSpark/MTP pack mode; template cache warm/revisit checks pass at M=12
  (`mock_reuse=1 full_hit=1`; e.g. pos=107 M=12 total 643/625 lines in logs).

### Upload bytes (`VJ_DS41_VERIFY_MRI=1`, pos=106)

| run | M | max_d dispatches | upload_calls | upload_bytes | input_upload_bytes | ar_upload_bytes |
|---|---:|---:|---:|---:|---:|---:|
| before, base pack (`logs/test_m12_mri.log`) | 6 | 601 | 1 | 61,440 | 61,440 | 0 |
| before, base pack (`logs/test_m12_mri.log`) | 12 | 704 | 1 | **2,949,696** | 2,949,696 | 0 |
| after, base pack (`logs/live_test_m12_mri.log`) | 6 | 613 | 1 | 61,440 | 61,440 | 0 |
| after, base pack (`logs/live_test_m12_mri.log`) | 12 | 625 | 1 | **122,880** | 122,880 | 0 |
| after, DSpark/MTP (`logs/live_test_m12_mtp_mri.log`) | 6 | 631 | 1 | 61,440 | 61,440 | 0 |
| after, DSpark/MTP (`logs/live_test_m12_mtp_mri.log`) | 12 | 643 | 1 | **122,880** | 122,880 | 0 |

`122,880 = 12 * 5120 * 2 B` is exactly the raw BF16 embedding seed upload; the old FP32 HC/premix
upload path (2.95 MB offline / reported 4.72 MB live) is gone. Both runs have
`engram_upload_bytes=0`, `ar_upload_bytes=0`, one input upload.

### M=12 DSpark/MTP histogram: old 956 -> new 643

Old (`logs/test_m12_packets_dspark_dbg.log`, total 956) vs new
(`logs/live_test_m12_packets_mtp_final.log`, total 643, pos=106):

| packets | old M12 | new M12 | M6 after | note |
|---|---:|---:|---:|---|
| `vj_ds41_engram` | 2 | 2 | 2 | unchanged |
| `vj_ds41_engram_gather` | 24 | 24 | 12 | +2/token only (expected wide delta) |
| `vj_ds41_fp4_row_fast_m12` | 8 | 8 | 8 | unchanged |
| `vj_ds41_hc_pre` | 37 | **1** | 1 | -36; no fallback hc_pre tail |
| `vj_ds41_head_batch_m12` + `_prep` | 1+1 | 1+1 | 1+1 | wide head_batch |
| `vj_ds41_micro_aux` / `_micro_rms` / `pool_m12` | 4 / 44 / 4 | 4 / 44 / 4 | 4 / 44 / 4 | unchanged |
| `vj_ds41_ring_fuse` | 36 | **0** | 0 | fused away |
| `vj_ds41_rope_tail` | 36 | **0** | 0 | fused away |
| `vj_ds41_verify_main_tap` | 0 | 3 | 3 | compact seed main tap |
| `vj_ds41_verify_rope_ring_long_m` | 0 | 3 | 3 | compact seed rope/ring |
| `vj_ds41_verify_seed_bf16` | 0 | 1 | 1 | BF16 zero-host seed |
| `vj_dspark_tile_norm` / `q8_wave` / `quant` / `w4a8_m3` | 48 / 12 / 48 / 36 = **144** | **0** | 4/1/4/3 (M6) | old wide scalar tiles gone |
| `vj_ds41_verify_seed_norm12` / `q8wave12` / `quant12` / `w4a8_12` | 0 | 4 / 1 / 4 / 3 = **12** | 0 | new wide compact seed kernels |
| `vj_ds41_verify_ar_post_v5` (non-opt) | 80 | 0 | 0 | old unoptimized AR post |
| `vj_ds41_verify_ar_post_v5_opt` | 0 | 40 | 40 | opt AR post at boundary |
| `vj_verify_down_v5_combine` | 40 | **0** | 0 | old separate split-down combine |
| `vj_ds41_verify_combine_v5_opt` | 0 | 40 | 40 | fused into down |
| `vj_ds41_verify_router_onepass_m12` | 40 | **0** | 0 | folded with prep |
| `vj_verify_pmc_prep12` | 40 | **0** | 0 | old duplicate GU prep |
| `vj_verify_macro_router` | 0 | 40 | 40 | fused router+prep |
| `vj_verify_dense_v5_m12_q8` / `w4a4` / `w4a8` / `quant` | 12/40/41/42 | 12/40/41/42 | 12/40/41/42 | wide dense exact |
| `vj_verify_pmc_{pre,gu,down,hc}12` | 40 each | 40 each | 40 each | wide PMC exact |
| `vj_verify_macro_chain` / `macro_attn` (or `reduce` on split) | 40/40 | 40/40 | 40/40 | wide macro exact |
| `vj_woa_w4_verify_v3_m12` | 40 | 40 | 40 | wide WoA exact |
| **total** | **956** | **643** | **631** | |

At split positions the DSpark M12 count is `643 + 40 = 683` (one extra reduce/undo packet per
layer across the 128 cut), matching M6 `671 = 631 + 40` plus the same 12-token gather delta.
Base pack M12 is `625` (`643 - 18` DSpark proposal packets) and `665` at pos=118 (split).

## 2. Step-0 M=12 divergence root cause

**Primary root cause (CPU-reproduced bit-exact bug):** `ops/kernels/vj_ds41_verify_csa_attn_m.hiph`
lacked the W72 `VJ_DS41_SKIP_IDX_SHORT` identity-selection path that
`ops/kernels/vj_ds41_verify_csa_mshared.hip` and `ops/kernels/vj_ds41_verify_csa_v2.hip` already
had. With promoted `VJ_DS41_SKIP_IDX_SHORT=1`, the query-side indexer select launches are skipped
whenever `pos0 + M - 1 < 512` (and the suffix-only M=12 window crosses the short `cv <= n_sel`
region), so the `sel` image is stale/poisoned. `vj_ds41_verify_csa_attn_m` (and the Split-KV M
templated body) still loaded `sel` and indexed `cmp` through it instead of selecting
`idx = j` for `cv <= n_sel`, producing wrong attention rows for M=12 before any `k=0` step
(`b90d4da56bb698d8 -> ad076d4e4e0d288d` on `P_REPEAT_64 suffix_only M=12`).

Fix (in `lane.patch`): compute `const bool short_idx = cv <= a.n_sel;`, skip the `sel` LDS load
when `short_idx`, and use `short_idx ? int32_t(j) : csa_ultra_uniform(sel[j])` in the shared
`verify_csa_body` loop (covers both scalar and Split-KV instantiations, M=2..12).

Test that caught it and locks it down: `test_ds41_verify_batch_attn` already poisons `sel` to
`-1234567` and requires bit-exact identity attention for all tokens with `cv <= n_sel`; before
the fix it failed at line 279 across the M=2..12 loop (including M=12). After the fix the full
test passes, and the lane adds explicit M=12 regression coverage:
* `numerical(20, 12, true)` (M=12 scalar path) and `numerical(500, 12, true, 4)` (M=12 Split-KV);
* an M=12 boundary negative control: with `n_sel` forced below `cv` and `sel` poisoned, output
  must change (so an over-broad identity skip cannot silently mask long-context selection).

**Secondary M=12 parity/dispatch bugs fixed in the same lane:**
1. `vj_ds41_verify_ar_post_v5.hip`: `vj_ds41_verify_combine_v5` and `_opt` had `a.M > 6 -> return;`
   (silent no-output for M=12 if selected). Guard is now `a.M < kMinM || a.M > kArV5MaxM` with
   `kArV5MaxM = 12`; host dispatch/template keys (`ar_opt`, `combine_v5`, `fused_v5`, AR opt select)
   were widened from `M <= 6` to `M <= kArV5MaxM`. This also fuses split-down AR into
   `combine_v5_opt` and removes `vj_verify_down_v5_combine`.
2. `core/ds41_verify_macro.hpp`: `fold_gu` only accepted `vjburst::prep` for `M > 6`; the live
   wide PMC GU prep is `vjpmc::prep` (`vj_verify_pmc_pre12`), so macro router fusion failed and
   left both `router_onepass_m12` and `pmc_prep12`. `fold_gu` now accepts either wide prep,
   eliminating the duplicate prep packet and selecting `vj_verify_macro_router`.
3. `compact_seed` was gated `M <= 6` in `core/ds41_verify_compact.hpp` and template keys, and the
   verify compact kernels only had scalar six-row pointer-table seeds. M=12 therefore fell back to
   144 DSpark tile launches plus unfused ring/rope tails. This lane adds four stride-based M=7..12
   compact-seed kernels (`vj_ds41_verify_seed_norm12`, `_quant12`, `_q8wave12`, `_w4a8_12`, in the
   existing `vj_ds41_verify_compact.hsaco` with matching `.kernargs` and `hsaco_gates.txt` entries)
   and widens the host `compact_seed` gate/cache key to `M <= vjburst::width (12)`. The M<=6 scalar
   seed path is untouched.
4. `zero_host` and byte-aware caching were gated `M <= 6` in `core/vm_engine.cpp` and template keys;
   widened to `M <= vjburst::width`. M=12 now takes the BF16 device seed (`upload_bytes=122,880`)
   and keeps template warm/reuse parity instead of falling back to FP32 host seed uploads.

## 3. `M <= 6` gate audit (all listed sites checked)

| site | M<=6 gate | disposition |
|---|---|---|
| `core/ds41_dispatch_hot.cpp` AR V5 opt selection | `M <= 6` | widened to `M <= sp::kArV5MaxM` (12); M12 uses `ar_post_v5_opt` |
| `core/ds41_dispatch_hot.cpp` template key `compact_seed` | `M <= 6` | widened to `M <= vjburst::width` (12) |
| `core/ds41_dispatch_hot.cpp` template key `ar_opt`, `combine_v5` | `M <= 6` | widened to `M <= vjds41split::kArV5MaxM` (12) |
| `core/ds41_dispatch_hot.cpp` split-down `fused_v5` | `M <= 6` | widened to `M <= sp::kArV5MaxM` (12) |
| `core/vm_engine.cpp` `zero_host` engram-step guard | `M <= 6u` | dropped; bounded by `ds41_en_->max_batch()` |
| `core/vm_engine.cpp` `zero_host` verify path | `M <= 6u` | widened to `M <= vjburst::width` (12) |
| `core/vm_engine.cpp` `compact_seeds` boundary flag | `M <= 6` | widened to `M <= vjburst::width` (12) |
| `core/vm_engine.cpp` verify symbol binding | compact symbol binding | binds 4 new wide seed symbols when `COMPACT_SEED`; existing M<=6 symbols untouched |
| `core/ds41_verify_macro.hpp` `fold_gu` prep acceptance | M>6 only accepted `vjburst::prep` | accepts `vjpmc::prep` too; M<=6 still requires compact prep |
| `core/ds41_verify_compact.hpp` seed width | `M <= ds::kMaxRows (6)` | widened to 12; M<=6 branch unchanged; M>6 uses new wide kernels |
| `ops/kernels/vj_ds41_verify_ar_post_v5.hip` `combine_v5*` | `a.M > 6` return | widened to `kMinM..kArV5MaxM (12)`; covers both opt/non-opt |
| `ops/kernels/vj_ds41_verify_csa_attn_m.hiph` short-idx identity | missing `short_idx` path | restored identity `cv <= n_sel` for scalar + Split-KV (M2..12) |
| `vj_ds41_verify_dense_v5_m12.hip` | validates `M > 6 && M <= width` | already wide; M12 histogram shows q8 12 / w4a4 40 / w4a8 41 / quant 42 |
| `vj_ds41_verify_woa_v3.hip` | `kMaxM = 12` | already wide; M12 WoA 40 |
| `pmc_gu12` / `pmc_down12` / `pmc_hc12` / `pmc_pre12` | `VJ_VERIFY_MAXM=12` | already wide; M12 40 each |
| `macro_router` / `macro_chain` / `macro_attn` / `macro_reduce` | wide branch / M12 path | already wide; M12 40 each; `macro_router_v2` intentionally M<=6 |
| `csa_splitkv_m` | `kMaxRows=12` | same fixed `attn_m.hiph` body; M12 Split-KV tests pass |
| `head_batch` | `head_batch_m12` | already bound/selected; M12 histogram 1, `test_ds41_head_batch_cpu` pass |
| `vj_ds41_verify_seed_bf16` | uses `grid_y = M`, no M cap | used at M=12; `test_w71_verify_seed_bf16_cpu` M=12 layout pass |
| `tile_fuse`, `collapse`, `hc_pmc_v2`, `pmc_down_fast`, `pmc_gu_fast`, `dense_v5_m6`, `macro_router_v2` | intentionally `M <= 6` | retained: M12 selects its existing wide m12/burst/PMC objects; M<=6/M<=4 paths unchanged |
| Raw M=1 path | not touched | zero diff in raw-only files |

## 4. Strict gate results (`--max-vgpr 48`, plain then `--audit`)

Staged objects: `hsaco/*.hsaco`; hashes in `hsaco/SHA256SUMS`. Logs: `gate_logs/*_plain.log`,
`gate_logs/*_audit.log`; CMake build-gate log `logs/gate_build_live.log`. All plain gates exit 0;
CMake strict gate hard limits are 24,576 B `.text`; every object is under 16 KB total `.text`,
all fixed LDS under 16 KB, zero spills, zero FLAT, zero `s_bfe_i64`.

| object | kernels (VGPR / LDS / .text B) | max VGPR | max LDS | total .text | spills | FLAT | BFE64 | plain | audit notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `vj_ds41_verify_compact.hsaco` | combine_v5 40/968/2568; combine_v5_opt 40/968/2420; main_tap 14/0/328; seed_norm12 9/0/812; seed_quant12 10/0/984; seed_q8wave12 29/0/2204; seed_w4a8_12 35/4608/2872 | 40 | 4608 | 13,112 | 0 | 0 | 0 | PASS | new seed kernels: norm/quant/q8wave PASS, w4a8 only `low_x4_per_wait` flag; pre-existing main_tap has terminal-drain diagnostic, combine low-x4 flag; no spills |
| `vj_ds41_verify_ar_post_v5.hsaco` | ar_post_v5 39/1932/5160; ar_post_v5_opt 39/1932/5148 | 39 | 1932 | 10,524 | 0 | 0 | 0 | PASS | low_x4_per_wait advisory only |
| `vj_ds41_verify_csa_attn_m.hsaco` | csa_attn_m 40/12404/5100 | 40 | 12404 | 5,100 | 0 | 0 | 0 | PASS | low_x4_per_wait advisory only |
| `vj_ds41_verify_csa_splitkv_m.hsaco` | rope_ring_long_m 30/0/6596; csa_splitkv_m 38/10288/3768; csa_splitkv_reduce_m 20/20/3756 | 38 | 10288 | 14,252 | 0 | 0 | 0 | PASS | split low-x4 advisory; pre-existing rope/reduce terminal-drain diagnostics |
| `vj_ds41_verify_macro_attn.hsaco` | macro_attn 41/11380/6212 | 41 | 11380 | 6,212 | 0 | 0 | 0 | PASS | 5-wave >40 accepted; low_x4_per_wait advisory |
| `vj_ds41_verify_macro_reduce.hsaco` | macro_reduce 30/20/4616 | 30 | 20 | 4,616 | 0 | 0 | 0 | PASS | PASS |

The four new seed kernels each end with `__builtin_amdgcn_s_waitcnt(0)`; their audit entries are
clean PASS or advisory-only. `ops/kernels/hsaco_gates.txt` adds the four new symbol manifest
entries (required for gate/scanner registration); `CMakeLists.txt` was not modified.

## 5. CPU parity and regression test results

Build: `cmake -S repo -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_FLAGS=-ffp-contract=off`; all builds `nice -n 15 -j2` under `$WORK`.

| test | result | evidence |
|---|---|---|
| `test_ds41_verify_m12_packets_cpu <pack>` (base) | **rc 0** | `logs/live_test_m12_packets_final.log`; M12 pos106 625, pos118 665, template reuse/full hit; asserts per-symbol M12 counts |
| `VJ_DS41_PACK_TEST_MTP=1 test_ds41_verify_m12_packets_cpu <pack>` | **rc 0** | `logs/live_test_m12_packets_mtp_final.log`; M6 631, M12 pos106 643, pos107 643 reuse, pos118 683; old 956/1032 eliminated |
| `test_ds41_verify_m12_packets_cpu --math` | **rc 0** | `logs/test_m12_packets_math_final.log` (M7..12 scalar replay) |
| `test_ds41_verify_m12_cpu` | **rc 0** | `logs/live_test_ds41_verify_m12_cpu.log` |
| `test_ds41_verify_batch_attn` (incl. M12 short-idx poisoned-sel + negative control) | **rc 0** (`elapsed=240.55 rc=0`) | `logs/live_test_batch_attn_final.log` |
| `test_ds41_verify_ar_post_split` | **rc 0** | `logs/live_test_ds41_verify_ar_post_split.log` |
| `test_ds41_verify_pmc_kill_cpu` | **rc 0** | `logs/live_test_ds41_verify_pmc_kill_cpu.log` |
| `test_ds41_verify_woa_v3_fast_cpu` | **rc 0** | `logs/live_test_ds41_verify_woa_v3_fast_cpu.log` |
| `test_ds41_head_batch_cpu` | **rc 0** | `logs/live_test_ds41_head_batch_cpu.log` |
| `test_ds41_verify_macro_fuse_cpu` | **rc 0** | `logs/live_test_ds41_verify_macro_fuse_cpu.log` |
| `test_ds41_verify_macro_chain6_cpu` | **rc 0** | `logs/live_test_ds41_verify_macro_chain6_cpu.log` |
| `test_ds41_verify_csa_ar_sol_cpu` | **rc 0** | `logs/live_test_ds41_verify_csa_ar_sol_cpu.log` |
| `test_ds41_verify_compact_cpu` | **rc 0** | `logs/live_test_ds41_verify_compact_cpu.log` |
| `test_ds41_verify_ar_v5_cpu` | **rc 0** | `logs/live_test_ds41_verify_ar_v5_cpu.log` |
| `test_ds41_verify_zero_host_cpu` | **rc 0** | `logs/live_test_ds41_verify_zero_host_cpu.log` |
| `test_ds41_verify_sol_v2_cpu` | **rc 0** | `logs/live_test_ds41_verify_sol_v2_cpu.log` |
| `test_w71_verify_seed_bf16_cpu` | **rc 0** | `logs/live_test_w71_verify_seed_bf16_cpu.log` |
| `test_w72_verify_wins_cpu` | **rc 0** | `logs/live_test_w72_verify_wins_cpu.log` |
| `test_ds41_verify_vs_m1_parity`, `test_ds41_verify_host_zero`, `test_ds41_verify_host_fast`, `test_ds41_verify_dense_v4_cpu`, `test_ds41_verify_dense_v6_cpu`, `test_ds41_verify_down_v4_cpu`, `test_ds41_verify_collapse_cpu`, `test_ds41_verify_gu_compact_cpu`, `test_ds41_verify_qkv_dual_cpu`, `test_ds41_verify_router_onepass_cpu`, `test_ds41_verify_woa_v4_cpu`, `test_ds41_verify_reg_tile_cpu` | **rc 0** | `logs/cpu_suite_summary.txt` (pre-rebase full sweep); live subset in `logs/live_cpu_suite_summary.txt` |
| privacy audit `tools/privacy_audit.sh` | **PASS** | `logs/privacy_audit.log` |

## 6. Arena / memory check

No new device buffers or persistent arena allocations were added. The new compact-seed kernels
address existing verify layout spans/rows (host `row_span` verifies the linear per-token lanes);
M=12 fallback scratch reported by bring-up remains **7.0 MiB** (`logs/live_test_m12_packets_final.log`),
and the certified per-rank ceiling constant remains `kCertifiedArenaBytes = 32,427,003,904` B =
**30.2 GiB** (`core/vm_engine.cpp`). The `--arena-gib > 30.2` refusal in
`tools/certify_mtp_and_caching.py` is untouched. Combined with the upload reduction to 122,880 B,
the change moves in the direction of lower host/HBM2 staging pressure, not higher.

## 7. Deliverables in this directory

* `RESULT.md` (this file)
* `lane.patch` — residual non-empty patch on current live HEAD `6213e41` (adds
  `docs/w87_ds41_m12_verify.md`); verified with exact command
  `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check /srv/dev-bulk/vj-ds41-swarm/w87_ds_m12_fused/lane.patch`
  = rc 0. Live HEAD `6213e41` already contains the byte-identical 12-file implementation delta.
* `lane.golden-57fc767.patch` — full 12-file code delta against task baseline
  `golden-ds41-handoff` (`57fc767`), clean-worktree `git apply --check` = rc 0.
* `lane.rebased-12e8888.patch` — merged 12-file delta against live predecessor `12e8888`;
  `git -C live apply --reverse --check` = rc 0 (provenance).
* `hsaco/*.hsaco` + `hsaco/SHA256SUMS`
* `gate_logs/*_{plain,audit}.log` and `logs/gate_build_live.log`, `logs/privacy_audit.log`
* isolated builds: `build-cpu/` (`-DVEGAJET_CPU_ONLY=ON`), `build-gpu/` (TheRock hipcc)
* full test/build logs under `logs/` (`live_cpu_suite_summary.txt`,
  `live_test_m12_packets_final.log`, `live_test_m12_packets_mtp_final.log`,
  `live_test_m12_mri.log`, `live_test_m12_mtp_mri.log`, `live_test_batch_attn_final.log`)
