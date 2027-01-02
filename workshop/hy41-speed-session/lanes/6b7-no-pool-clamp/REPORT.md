# HY4.1 Phase 6B-7 — slot-major tiles across pool boundaries

**Offline CPU verification: PASS.** Base `5315a2e61d172868cef4afbf91cd8a51584e3a93`. `6b7-no-pool-clamp.patch` is the unmodified `git diff 5315a2e` (SHA-256 `b5f1b353a1b2cc41da969f937824c8c8a41494f321b02504e9122ccb204fbde5`). No new kernels, ABI changes, guard changes or allocation changes. The engine was compiled and linked, not executed. No device or queue access. GPU token parity, throughput and engine `lists_us` remain unmeasured.

## Changes

- `WideSpecPlan::propose` no longer caps offers by pool offset. Quota, budget, context, confidence and per-home limits remain. Only if the resulting pass has ≤4 rows does the planner compact it to the old single-pool, bases-first layout. The draft callback may now be consulted before that fallback is known. Legacy launch code and solo scheduling are unchanged.
- `hy41_engine_rows.inc` retains the checks on count, home, contiguity, context, far position and cache region. The old one-pool refusal is gone. `wide::direct_tile` tests **both** endpoint depths for the layout key. No pool-offset bit is needed.
- On this base RMP already wraps in `rmp_row` and `vj_hy41_rmp.hip`; `wide::Plan` did **not** yet have an RMPI mapping. As requested, multi-row wide sparse cores now always use `indep_attn::pack` → `vj_hy41_rmpi_sp_k2/k3/k4`, independent of alignment. Failed packing fails closed. Each row has its own gathered cache and `pos`; packing proves the scalar inverse. `Plan::build` checks the ABI sizes and compiles one checked position copy per row. The region length varies from 2045 to 2048 tokens, always 128 blocks and 32 partial rows on this arm, so the grid stays fixed.

## Boundary and causality audit

- `make_placed` passes tile-local `r` to `far::patch`. `stage_pos(start+r,r) = start%4+r`, matching RMQ's `rm_row` and `lin_cell` sparse store. The largest index is 6, end-exclusive ≤7, within the two allocated tiles (8 rows). A compile-time bound covers the maximum. Scalar reverse replay and SynthGuard check the real spans. Window RMQ/RMC use linear positions; the window length is 512, ring 1024, with individual addresses reduced modulo 1024. The union of four windows is only 515 rows. Replays include crossing ring wraps.
- `far::rows_pack` merges consecutive scalar writers with common cache pointers. The merged pack has `row=0`, `gx=2`. For `s=start%4`, active groups satisfy `4g < s+count`; tile `((start-0)%4+0)/4+g = g`. Group 0 updates columns `[s,min(4,s+count))`, group 1 `[0,s+count-4)` if active. Masked read-modify-write preserves other values and scales. Global pool `start/4+g` resides at record `start/4+g-512`. `far::spans` checks both full staging tiles and exactly `p1-p0+1` records through the last row, plus the store's key/screen extent through that row.
- At `start=3075,count=4`, stage rows **3,4,5,6** update pool 768 column 3 and pool 769 columns 0–2 (records 256 and 257). Store closes at `e=3-s=0` using prior raw positions 3072–3074 and fresh row 0, not the later drafts. The 64-row raw ring cannot alias those inputs. The holding ranks publish key/screen 768. Row 0 scans `[0,768)`; rows 1–3 scan `[0,769)`. Merge appends each row's own pool; gather reads the packed records into separate regions. RMPI positions are **2047,2044,2045,2046**, masking the own pool to its causal prefix. Rejected positions are overwritten before reuse.
- Actual sparse issue order is RMQ → store → [unfused index W] → pack → query → scan → merge → gather → RMPI. Store may overlap RMQ, and query may overlap pack. **Pack, scan, merge, gather and RMPI carry barriers**; thus store completes before scan, pack before gather, and gather before attention. The tests check these dependencies through all sparse layers, plus rank tags, mailboxes and fence boundaries.
- `direct_shape` uses the last row, which is the maximum because engine validation enforces consecutive far rows. `scan_part` produces monotone interval endpoints; `far_direct` loads the union and filters each row by `first,n`. The plan patches both fields per row and the tag. Screened scan and merge patch per-row `own` and tags; gather addresses are static. The last direct pool is `3072*3=9216` (positions 36864–36867). A tile reaching 36868 must switch keys and use screened scan on **every** rank. The test requires an old-plan miss, guarded rebuild, and exact replay on that transition, not a stale cache hit.

## Verification

- `build/hy41_flash`: g++ 13.3 C++20, `-O2 -ffp-contract=off -DHY41_WITH_PROMPT`, rebuilt engine, prompt and eight common objects against the existing generated gate table; linked `-pthread -ldl`. `build/libs.log`, `build/engine.log`.
- `build/step.log`: ASan+UBSan, 123 wide rank/configuration cases (10 shapes × 3 ranks × 2 query modes × 2 scan regimes plus 3 mixed), plus legacy fallback, ownership, stream, cancellation, rollback and 12 DFly anchors. **1,323/1,323 replay comparisons, zero differences**: 123 × 9 ordinary transitions including `0→1→2→3→0`, plus 24 × 9 starts at 36864–36872. `RowsPlan::same` compares every active kernarg byte and all dispatch metadata against a fresh `wide::merge` of the patched scalar lists. Each replay also runs the test-side bounds, inverse and ordering checks. Stable-key `check_layout` hits returned 0 without invoking validation.
- `build/spec.log`: ASan+UBSan, **662,608** mixed outcomes (1,296 + 46,656 + 614,656), all home-offset combinations, plus full-width copied continuations at 36864–36872, limits, EOS, replan and invalid completions. Both suites used `-O1 -g1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie`, leak detection enabled.
- `build/emu.log`: additional g++ `HY41_EMU` check using `build/emu_cross.cpp` and the existing Lane 2A independent fixture. **12/12** K=2,3,4 × starts 3072–3075: independent RMQI + RMPI sparse vs scalar, zero differing cache, part, QR, tmp, latent, gate or done bytes. This isolates the independent kernels; it is not end-to-end wide RMQ/pack/scan numerical emulation.
- `build/extra.log`: copy-draft (20,000 texts), RMP plan (162 row arguments), legacy rows (460,944 address words) and launch-cache (4,268,332 launches) passed. `git diff --check`, cached forward, working-tree reverse, and archived-base apply plus byte comparison of all six files passed.

### Release CPU replay (`build/release.log`)

101 warm iterations per rank, fused query, `VJ_HY41_DIRECT=4`. Times are **sums of three per-rank medians**, not engine timings. They include schedule, scalar patches, layout key, plan patch and cache hit.

| Tile counts | Packets/rank | Direct µs | Screened µs |
|---|---:|---:|---:|
| 4,4 | 1,137 | 82.270 | 86.162 |
| 4,4,4 | 1,644 | 139.781 | 144.242 |
| 3,3,3,3 | 2,151 | 156.553 | 134.742 |
