# Turbo-Max Pruning Contract — Independent Downstream Audit

**Lane:** `/srv/dev-bulk/builds/m5n/fast/agents/ctal`
**Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), static CPU source audit only. No compiles, no extractions, no GPU/gpuq, no network, no edits to `P`, `B`, or `R`.

## Scope Inspected
- `P/tools/m5n/vj_m5n_engine.cpp` (`tail_rows`, `tail_*` loads & dispatch, `row_exchange`, `cell_args`, `exchange_overlapped_fast`, `mixer_and_routed_fast`, `join`, `record_rows`, buffer allocations)
- `P/tools/m5n/m5n_fast_mass.hpp` (`fast_mass::tail` CPU oracle)
- `P/tools/m5n/m5n_fast_bench.inc` (`mass` bench op)
- `P/tools/m5n/m5n_spec_engine.inc` (`reading_prompt` transitions)
- `P/tools/m5n/m5n_hsa.hpp` (`dispatch` barrier/acquire/release semantics)
- `P/ops/kernels/m5n/vj_m5n_compact.hip` (`vj_m5n_group`, `vj_m5n_compact_up`, `vj_m5n_compact_down`)
- `P/ops/kernels/m5n/vj_m5n_low_down.hip` (`vj_m5n_compact_down` low-M variant)
- `P/ops/kernels/m5n/vj_m5n_latent_i8.hip` (`vj_m5n_latent_i8`)
- `P/ops/kernels/m5n/vj_m5n_latent_row.hip` (`up_lat_fast<4u>`)
- `P/ops/kernels/m5n/vj_m5n_moe_body.hiph` (`reduce_row<NC, Tight>`, fallback `router_topk_wg`/`router_plan_wg`/`moe_up_wg`/`moe_down_wg`)
- `P/ops/kernels/m5n/vj_m5n_moe_m_body.hiph` (`moe_up_m`, `moe_down_m`)
- `P/ops/kernels/m5n/vj_m5n_up_wide_body.hiph` (`VJ_UP_WIDE`)
- `P/ops/kernels/m5n/vj_m5n_row_i8.hiph`, `vj_m5n_row_i8_mix.hiph`, `vj_m5n_row_mix.hiph`, `vj_m5n_row_codec.hpp`, `vj_m5n_ar.hiph`
- `P/ops/kernels/m5n/vj_m5n_quick_row.hip`
- `P/ops/kernels/m5n/vj_m5n_route.hip` (stock comparison)
- `P/ops/kernels/m5n/m5n_abi.hpp`, `vj_m5n_glue_abi.hpp`, `vj_m5n_lanes_abi.hpp`
- `B/path-c/bench/tail.hip`, `B/path-c/bench/compile`, `B/path-c/bench/mass.cpp`, `B/path-c/host.py`, `B/path-c/bench/tail.gate`, `B/path-c/bench/d2.log`

---

## Executive Verdict

No downstream fixed-10 crash or stale-row overwrite breaks the **active** `M5N_TURBO_MAX` + `M5N_PACKED` + `M5N_INT8_ROWS` + `M5N_DIRECT_GROUPED12` path (`M=1..16` via `tail.hip` + `compact_up` + `compact_down` + `latent_i8`). Dense live indexing (`item.pad[0]`, `r.tokref`), `nitems[0]` gating, `r.ids` preservation, weight renormalization, tie-breaking, and `M=1..30` INT8 row-exchange layout/epoch indexing all align with the contract.

However, there are **4 concrete defects/gaps** (1 coverage/missing-source gap, 1 non-grouped pruning bypass in `tail.hip`, 1 `tokref=0` NaN/Inf amplification hazard, and 1 host `fused_route`/gating mismatch) plus several minor latent hazards documented by exact line below.

---

## Findings (by severity and exact line)

### [P0 / Audit Gap] Missing Kernel Sources for `tailquick`, `tailpick`, `tailgroup4`, `tailgroup8`
- **Locations:** `P/tools/m5n/vj_m5n_engine.cpp:713-716`, `2494`, `2510`, `2536`
- **Detail:** Under `#ifdef M5N_TURBO_MAX`, the engine loads four modules that do **not** exist in `P` or `B/path-c`:
  - `tailquick` / `vj_m5n_tail_quick` (GDP scalar `M == 1`, `focus == true`)
  - `tailpick` / `vj_m5n_tail_pick` (`M == 17..30`)
  - `tailgroup4` / `vj_m5n_tail_group` (`M == 17`)
  - `tailgroup8` / `vj_m5n_tail_group` (`M == 18..30`)
  Only `tail` / `vj_m5n_direct_route` (`B/path-c/bench/tail.hip`) is present in `P` / `B/path-c`.
- **Specific Risk (GDP scalar `M == 1`):** `P/ops/kernels/m5n/vj_m5n_quick_row.hip:28-29` hardcodes `r.tokref[l] = item.pad[0] = l;` and `r.nitems[0] = 10;`. If `vj_m5n_tail_quick` derives from it, it must compact kept edges via `__popc(keep_mask & ((1u << l) - 1u))`, set dropped `r.tokref[l] = 0u` and `r.w[l] = 0.0f`, leave `r.ids[0..9]` unchanged, and emit `r.nitems[0] = __popc(keep_mask)`.
- **Minimal Mitigation:** Audit those four `.hip` sources explicitly in this contract (verify `r.ids` unchanged, min 6 kept, ties drop later lanes, dropped `w=0`/`tokref=0`, dense `item.pad[0]`, exact `nitems[0]`, and `M=17` G=4 vs `M=18..30` G=8 grouping).

### [P1 / Contract Bug] `tail.hip` Non-Grouped `#else` Branch Drops Pruning When `a.rows > 1`
- **Location:** `B/path-c/bench/tail.hip:553-586` (specifically `575-585`)
- **Detail:** `pick_row_fast<false, true>` zeroes dropped weights `r.w` and computes `keep_mask`. For `a.rows == 1u` (`559-574`), it compacts kept edges using `p = __popc(keep_mask & ((1u << l) - 1u))`, sets dropped `tokref = 0u`, and writes `*r.nitems = __popc(keep_mask)`. For `a.rows > 1u` (`575-585`), it ignores `keep_mask`, writes all `10` items per row (`dst.pad[0] = p; r.tokref[p] = p;`), and sets `*r.nitems = a.rows * 10`.
- **Impact:** Inactive under `B/path-c/bench/compile` (which sets `-DM5N_DIRECT_GROUPED12=1 -DM5N_ROUTE_WAVES=16`), so only latent if `tail.hip` is compiled without `M5N_DIRECT_GROUPED12` or `M5N_DIRECT_GROUPED`.
- **Minimal Mitigation:** Either `static_assert` / `#error` if `EnablePrune` path runs with `a.rows > 1u` in the `#else` branch, or write `r.tokref[p] = 0u` / `dst.ntok = 0` / compact kept edges via an LDS scan (prefer `#error` / host guard if `#else` is strictly `M == 1`).

### [P1 / Latent Hazard] `pick_row_fast` Hardcodes `t < 16u` Pruning Gate
- **Location:** `B/path-c/bench/tail.hip:316-320`
- **Detail:** `if (t < 16u && ((prune_mask >> t) & 1u))` silently skips pruning for rows `t >= 16` even if `EnablePrune == true` and a caller passes a 30-bit mask for `M = 17..30`.
- **Impact:** Safe for `GROUPED12` (`M <= 16`) and `GROUPED` (`M <= 4`), latent trap if `pick_row_fast<..., true>` is reused for `M > 16` (`tail_pick`).
- **Minimal Mitigation:** Make the row-count bound match the kernel contract (e.g., parameterize `prune_mask` as separate `(mask, permille)` args or `static_assert` / document `M <= 16` on the packed 16/16 `DirectRoute::prune_mask` overload).

### [P1 / Blast-Radius Hazard] Unconditional `a.part[tokref]` Read Amplifies Any `NaN`/`Inf` in `mpart[0]`
- **Locations:**
  - `P/ops/kernels/m5n/vj_m5n_moe_body.hiph:450-458` (`reduce_row<NC, Tight>`, called by `vj_m5n_latent_i8.hip:21-24`)
  - `P/ops/kernels/m5n/vj_m5n_latent_row.hip:28-61, 83-94` (inactive under `use_int8 == true`, active only when `!use_int8` per `vj_m5n_engine.cpp:2360-2361`)
  - `P/ops/kernels/m5n/vj_m5n_row_codec.hpp:19-22` (`row8::peak`)
- **Detail:** Dropped edges set `r.w = 0.0f` and `r.tokref = 0u`. Because `kMinKeep = 6` and `M >= 1`, `live >= 6`, so item 0 always has `pad[0] == 0` and `ntok >= 1`; `compact_down` always writes `mpart[0 * 768 + 0..767]`. For any **finite** value in `mpart[0]`, `0.0f * finite == ±0.0f` is arithmetically benign. However, `reduce_row` reads `mpart[0]` unconditionally for every dropped edge. If `mpart[0]` ever holds `NaN` or `±Inf`, `0.0f * NaN` / `0.0f * (±Inf)` produces `NaN`, poisoning **every token in the batch that dropped an edge** (not just the token owning edge 0). `row8::peak()` turns `NaN` into `+inf`, aborting the entire 3-rank exchange.
- **Minimal Mitigation:** In `reduce_row` (`vj_m5n_moe_body.hiph:453-458`), skip the `a.part` load (or substitute `0.0f`) when `w[k] == 0.0f`. (Same check in `vj_m5n_latent_row.hip` if ever used with pruning.)

### [P2 / Host Route Mismatch] `fused_route` Ignores `low_options & 2` and Routes Non-`single` `M == 1` to `tail_direct`
- **Locations:** `P/tools/m5n/vj_m5n_engine.cpp:2465-2467, 2501-2511, 2533-2539`
- **Detail:**
  1. Line `2501`: `const bool fused_route = drops ? M<=16 : (low_options & 2) && moe && M >= 2 && M <= 8;`
     When `drops != 0`, `low_options & 2 == 0` is ignored: `M <= 16` unconditionally dispatches `s.tail_direct`.
  2. When `M == 1` on **any sparse attention layer** (`gdp == false` -> `focus == false`, `single == false`), or on a GDP layer with `low_options & 2048 == 0` or `!b.q.packed`, `drops == 1 && !single && fused_route == true`, so `M == 1` runs `s.tail_direct` (`GROUPED12`, 512 threads, 2112 B LDS), whereas unpruned `M == 1` ran `s.pick` + `s.group[0]`.
  3. On GDP layers with `single == true` (`focus && M == 1`), line `2494` dispatches `s.tail_quick` with `One{ka, tail_permille}` (no `drops` bitmask). This is consistent only because `exact_anchor == true` clears bit 0 for `M == 1`, making `drops == 0` (so `s.quick_row` runs instead).
- **Minimal Mitigation:** Decide explicitly whether `tail_direct` is intended for non-`single` `M == 1` and whether `low_options & 2 == 0` should fall back to `tail_pick` + `tail_group[0]`. If fallback is intended for benchmarking/isolation, use `drops ? ((low_options & 2) && M <= 16) : ...` (or guard `M >= 2`).

### [P2 / Host Gating Gap] `tail_rows()` Does Not Check `!replay` or `lanes > 1`
- **Locations:** `P/tools/m5n/vj_m5n_engine.cpp:523-529` (`row_exchange`) vs `603-612` (`tail_rows`)
- **Detail:** `row_exchange()` checks `kCompact && lanes>1 && vm::row8::use_rows(block,M,vm::kLaneMaxRows,use_int8) && fast_m() && cells && half && merged()`. `tail_rows()` checks only `!tail_permille || !lane_step || !use_int8 || reading_prompt`.
  - Under `replay == true`: for `M == 1`, `canonical_row()` (`1628`) returns `false` so `record_rows` (`3680`) takes the non-lane path (`lane_step == false`). For `M >= 2`, `lane_step` can still be `true` while `replay == true`, so `tail_rows()` enables pruning during GDP replay.
  - Also `tail_rows()` does not check `lanes > 1` directly (relies on `record_rows` enforcing `fast_m()`).
- **Minimal Mitigation:** Guard `tail_rows()` with `|| replay || lanes <= 1` (or `|| !row_exchange(0)`? No, keep block-independent check `|| replay || lanes <= 1`).

### [P2 / Pre-existing Exchange Hazard] Non-Finite Abort Sets Only Local `a.status` Without Publishing `a.seq`
- **Locations:** `P/ops/kernels/m5n/vj_m5n_row_i8.hiph:46-49, 75-80`, `vj_m5n_row_mix.hiph:46-50`, `vj_m5n_ar.hiph:45-48`, `vj_m5n_engine.cpp:2120`
- **Detail:** `a.status` is per-rank (`r[k].status`, line `2120`). If one rank hits `!__builtin_isfinite(m)` in `row8::Exchange::fetch`, it writes its own `*a.status = 1u` and returns `false` without storing `a.seq` to peers. The two healthy peers check their **own** `*a.status` after 50 µs (`elapsed > 1250ull`), still read `0`, and spin for the full `50000000ull` ticks (2 s) before timing out. (Also, `row8::Exchange::fetch:70-80` and `row_fp16::fetch:42-52` poll without `__builtin_amdgcn_s_sleep(1)`.)
- **Minimal Mitigation:** Pre-existing, not pruning-specific; keep unchanged for minimal patch, or optionally use a shared/broadcast abort flag or publish a poison sentinel on non-finite exit if fast fault abort is needed.

### [P3 / Defensive] Pre-existing / Unreachable Minor Edge Cases
1. **`B/path-c/bench/tail.hip:430` (`GROUPED12`):** `atomicOr(info + id, 1u << row)` has no `id < 512` check if all keys are `<= kNone` or `NaN` (`id == 0x7fffffffu`), matching stock `vj_m5n_route.hip:330`. Also `a.rows <= 16` is checked only on host (`vj_m5n_engine.cpp:2501`), not on device.
2. **`B/path-c/bench/tail.hip:63, 165` (`prune_tail_scalar` / `prune_tail_wave`):** Unlike `fast_mass::tail` (`m5n_fast_mass.hpp:13,19`), negative/NaN individual weights do not throw; `!(total > 0.0)` returns full `keep_mask` (fail-closed for pruning, propagates NaN downstream).
3. **`P/ops/kernels/m5n/vj_m5n_compact.hip:227, 244-254` and `vj_m5n_low_down.hip:425-445`:** If an emitter ever produced `it.ntok == 0`, `dotrow<2>` would run on uninitialized LDS `L.x` (no global store due to `t < nt` guards). Safe with `tail.hip` (`ntok >= 1`).
4. **`B/path-c/bench/tail.hip:486` (`GROUPED12`):** `dst.pad[1]` is left uninitialized; verified unused by `vj_m5n_compact.hip` and `vj_m5n_low_down.hip`.

---

## Verified Contract Checks (PASS)

1. **`r.ids` unchanged & weights renormalized:** `tail.hip:314-326` writes exact sorted `my_id` to `ids[off]` and post-`prune_tail_wave` `mw` to `w[off]`. `prune_tail_wave` (`158-200`) computes `total`, `limit`, `kept`, `dw`, `renorm = total / kept` in `double` matching `fast_mass::tail` (`m5n_fast_mass.hpp:9-28`), keeps `>= kMinKeep` (`6`), and uses highest-bit smear (`pref |= pref >> {1,2,4,8}; __popc(pref) - 1u`) to break exact ties by dropping the later lane.
2. **Dropped `w == 0` and `tokref == 0`:**
   - `GROUPED12` (`tail.hip:188, 430, 467-469`): dropped edges do not call `atomicOr`, zero `mw`, and write `r.tokref[...] = 0u`.
   - `M5N_DIRECT_GROUPED` (`tail.hip:511, 551`): dropped edges write `chosen[p] = 0xffffffffu`, skip `atomicOr`, and write `r.tokref[i] = 0u`.
   - Scalar `#else` (`a.rows == 1u`, `tail.hip:570`): dropped edges write `r.tokref[l] = 0u`.
3. **Only live edges grouped & dense `item.pad[0]`:**
   - `GROUPED12` (`tail.hip:430-490`): `info[0..511]` holds 16-bit live row masks, byte totals `(tok << 24) | (grp << 16)` (max `160 <= 255`), `info[512..519] == 0`, `info[520..527]` hold wave totals, `i == 10` reads virtual expert `512` (max index `512 + 8 + 7 = 527 < 528` allocated at `vj_m5n_engine.cpp:2508`) to write `*r.nitems`. For live edges: `pos = (meta >> 24) + rank`, `dst.pad[0] = pos` when `slot == 0`, `r.tokref[...] = pos`.
   - `dst.tok` byte slots `((slot >> 1) << 2) + (slot & 1)` (`tail.hip:489`) match `vj_m5n_compact.hip:232` and `vj_m5n_low_down.hip:408`.
4. **Packed expert `compact_up` / `compact_down` indexing & stale rows:**
   - `vj_m5n_compact.hip:206-208, 227-271`: gates on `if (item >= arg.nitems[0]) return;`, reads `base = it.pad[0]` directly (never `item * 4`), masks all global stores by `t < nt`, handles `nt` in `1..4` (G=4) and `1..8` (G=8).
   - `vj_m5n_low_down.hip:381-383, 403, 425-445`: inactive under `M5N_TURBO_MAX` (`vj_m5n_engine.cpp:2329` requires `!rows_down`), and also gates on `nitems[0]` and uses `it.pad[0]`.
   - `s.items`, `s.mh`, `s.hsc`, `s.mpart` (`vj_m5n_engine.cpp:1048-1053`) are sized for `item_capacity(M) = 10 * M` (`M <= 30`) with `4x`/`16x` headroom over dense `live <= 10 * M`.
   - `M=17` vs `M=18`: `s.tail_group[M > 17]`, `s.xup[M > 17]`, `s.row_down[M > 17]`, and LDS `1584u * (M > 17 ? 8u : 4u)` (`vj_m5n_engine.cpp:2332, 2337, 2536, 2578`) agree consistently across the G=4/G=8 boundary (`sizeof(Acts) == 1584 * M5N_GROUP` at `vj_m5n_compact.hip:218`).
5. **Barriers & fences (dispatcher + exchange):**
   - `tail_direct` (`vj_m5n_engine.cpp:2507`, `barrier = false`) follows `stage1_lanes`/`conv_parallel` (which carries `!select && !replay_gdp` barrier after `launch(s, t0)` / `layernorm` writes `s.lg`).
   - `tail_group` (`2536`) carries `barrier = !(gdp && !replay_gdp)`, waiting either on `recur`'s `barrier = true` (`2529`) or directly on `tail_pick`.
   - `stage2` (`2573-2578`) runs `stage2_lanes` with `barrier = true` (when `prep_wgs != 0`) or `xup` with `barrier = true` (when `prep_wgs == 0`), so `s.items`/`s.nitems` are ordered before `compact_up`.
   - `compact_down` (`2338`) and `latent_i8` (`2362`) dispatch with `barrier = true` and `system_scope = true`.
   - `row8::Exchange<1024>/<256>` (`vj_m5n_row_i8.hiph`) and `row_fp16::fetch` (`vj_m5n_row_mix.hiph`) use 32-bit epochs (`layout >= kLaneCellClasses`, `vj_m5n_engine.cpp:2149`), alternating banks (`used[layout] & 1`), `s_waitcnt vmcnt(0)` + `__syncthreads()` + `__threadfence_system()` + `RELEASE` flag store + nontemporal exact-equality poll `x == a.seq && y == a.seq` + `buffer_wbinvl1_vol` before payload read.
   - `draft` block `-1` (`row8::use_rows(-1, ...) == false`) stays on FP16 `ar_cells` layouts `< kLaneCellClasses`, strictly disjoint from target INT8 `row_layout()` (`>= kLaneCellClasses`) and never prunes (`drops = (moe && !draft) ? tail_rows() : 0u`, `vj_m5n_engine.cpp:2490`).
   - `M <= 4 && !b.up.packed && rows_down && use_int8` explicitly aborts at `vj_m5n_engine.cpp:2350` rather than mixing FP16 `up_lat_fast` with INT8 `row_layout`.

---

## Verification Performed
- Pure read-only static inspection of all files listed under Scope Inspected.
- No compilation or extraction commands were run (none required for static contract audit), and no temporary files were written under `tmp/`.
- No source files outside `/srv/dev-bulk/builds/m5n/fast/agents/ctal/RESULT.md` were created or modified.
- No performance claims made.
