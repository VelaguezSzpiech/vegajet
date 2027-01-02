# Final Independent Turbo-Max Offline Review

**VERDICT: PASS** (0 P0, 0 P1)

**Lane:** `/srv/dev-bulk/builds/m5n/fast/agents/ctalfinal`
**Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), read-only inspection of `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, and `R=/srv/dev-bulk/builds/m5n/release`. No source edits, no GPU/gpuq, no network, no performance claims.

---

## Scope Verified

- `P/ops/kernels/m5n/vj_m5n_mass_abi.hpp` (lines 1-7)
- `P/ops/kernels/m5n/vj_m5n_mass.hiph` (lines 1-69)
- `P/ops/kernels/m5n/vj_m5n_quick_row.hip` (lines 1-60)
- `P/ops/kernels/m5n/vj_m5n_route.hip` (lines 1-513)
- `P/tools/m5n/vj_m5n_engine.cpp` (diff + lines 510-625, 680-765, 970-1075, 1620-1660, 2315-2590, 3669-3770, 4593-4920)
- `P/tools/m5n/build_engine.sh` (lines 1-233)
- `P/tools/m5n/m5n_fast_bench.inc` (lines 1-323)
- `P/tools/m5n/compact_abi.txt` (lines 1-49)
- `P/tools/m5n/m5n_fast_mass.hpp` (lines 1-29)
- `P/tools/m5n/m5n_spec_engine.inc` (lines 190-230)
- `P/tools/m5n/m5n_hsa.hpp` (`copy`/`to_device`/`dispatch`)
- `P/ops/kernels/m5n/m5n_abi.hpp`, `vj_m5n_router_fast.hiph`, `vj_m5n_compact.hip`, `vj_m5n_latent_i8.hip`, `vj_m5n_moe_body.hiph` (lines 420-490), `vj_m5n_moe_m_body.hiph` (lines 40-70), `vj_m5n_row_codec.hpp`
- `B/agents/ctal/RESULT.md` (prior audit against obsolete temp source)
- `B/host`, `B/path-c/rebuild`, `B/path-c/zero.py`, `B/path-c/build-bench.log`, `B/path-c/poll-bench.log`
- `B/path-c/bench/{one.cpp,mass.cpp,one.log,one.json,selected.log,prod.log,prod-quick.log,sim{1,2,3,4,6,8,10,12,16,17,20,24,30}.log,sim{16,17,30}.json,*.gate}`
- Disassembly of `B/path-c/bench/quick.hsaco` and `B/path-c/bench/tail.hsaco` via `bash "$B/verified-build"` (`tmp/quick.asm`, `tmp/tail.asm`)

---

## Resolution of Prior `B/agents/ctal/RESULT.md` P0/P1 Items

| Prior Item | Status | Evidence in Current Integrated Source |
|---|---|---|
| **[P0] Missing kernel sources for `tailquick`, `tailpick`, `tailgroup4`, `tailgroup8`** | **RESOLVED** | All four now exist in `P`: `vj_m5n_tail_quick` (`vj_m5n_quick_row.hip:10-58`), `vj_m5n_tail_pick` (`vj_m5n_route.hip:242-250`), `vj_m5n_tail_group` G=4/G=8 (`vj_m5n_route.hip:252-313`), and `vj_m5n_direct_route` (`vj_m5n_route.hip:326-411`). Built by `build_engine.sh:171-215` and mapped in `compact_abi.txt:16,47-49`. |
| **[P1] Non-grouped `#else` branch drops pruning when `a.rows > 1`** | **RESOLVED** | `vj_m5n_route.hip:49-51` enforces `#error Tail direct route requires the grouped scan` when `M5N_TAIL_DIRECT` is compiled without `M5N_DIRECT_ONLY` and `M5N_DIRECT_GROUPED12`. The non-grouped `#else` branch (`476-489`) is unreachable with `M5N_TAIL_DIRECT`. |
| **[P1] `pick_row_fast` hardcodes `t < 16u` pruning gate** | **RESOLVED** | `pick_row_fast` (`vj_m5n_route.hip:120-126,225-238`) now accepts explicit `(uint32_t cap, uint32_t* live)`. `vj_m5n_tail_pick` (`245-249`) decodes the full 32-bit `p.mask` for `M=17..30`. `vj_m5n_direct_route` (`338-346`) decodes `a.policy` with host-enforced `M <= 16` (`vj_m5n_engine.cpp:2512`). |
| **[P1] Unconditional `a.part[tokref]` read amplifies `NaN`/`Inf` in `mpart[0]`** | **RESOLVED** | Dropped edges now write `m5ntail::zero_ref = 32 * 10 * 4 * 4 = 5120` (`vj_m5n_mass_abi.hpp:6`) instead of `0`. Dedicated zero-initialized partial allocated at `mpart[5120 * 768]` (`vj_m5n_engine.cpp:1057-1061`). |

---

## Detailed Contract Checks

1. **Static zero partial at index `5120` (`m5ntail::zero_ref`):**
   - `vj_m5n_mass_abi.hpp:6` defines `zero_ref = 32 * 10 * 4 * 4 = 5120`.
   - `vj_m5n_engine.cpp:1057-1061` checks `items * 4 * kChunk > m5ntail::zero_ref` (`die`), allocates `(5120 + 1) * 768` floats, and zeroes `s.mpart + 5120 * 768` (3072 B) via synchronous `hsa_memory_copy` (`m5n_hsa.hpp:186-191`) for every rank.
   - `kMaxChunk = 32` is enforced (`vj_m5n_engine.cpp:415,4668`), so `item_capacity(32) = 320` and `320 * 4 * 4 = 5120 == zero_ref`.
   - `down_chunks() != 1` triggers `die` in both `tail_rows()` (`608`) and `exchange_overlapped_fast()` (`2339`). In `reduce_row<1, true>` (`vj_m5n_moe_body.hiph:452-458`), byte offset for `ref = 5120` is `15728640 + r * 4` (max `15731708`, inside allocation `15731712` and `uint32_t`).
   - All dropped-edge emitters write `m5ntail::zero_ref`: `vj_m5n_quick_row.hip:45`, `vj_m5n_route.hip:275`, `vj_m5n_route.hip:384`. Disassembly confirms literal `0x1400` (`5120`) in `tmp/quick.asm:782` and `tmp/tail.asm:856`.
   - No kernel writes to `mpart[5120]`: `vj_m5n_compact_down` (`vj_m5n_compact.hip:282`) and `vj_m5n_low_down` (`vj_m5n_low_down.hip:462`) write `<= 10 * M <= 300`; `vj_m5n_moe_down` (`vj_m5n_moe_body.hiph:436`, `vj_m5n_moe_m_body.hiph:148`) writes max slot `(319 * 4 + 3) * 4 + 3 = 5119 < 5120`. `s.pmpart` is a separate allocation.

2. **Scalar compact order (`vj_m5n_tail_quick`):**
   - `vj_m5n_quick_row.hip:12-16` matches `One{ka, tail_permille}` (`vj_m5n_engine.cpp:2503-2505`), `sizeof == 576`, `offsetof(cap) == 568` (disassembly loads `cap` from `s[4:5] + 0x238`).
   - `router_topk_quick_wg<false>(r, 0u)` selects top-10 (descending key, ascending expert ID on tie) and writes `r.ids[0..9]` and `r.w[0..9]`.
   - `m5ntail::prune_tail_wave(mw, l, pkt->cap)` (`vj_m5n_mass.hiph:27-68`) matches `fast_mass::tail` (`m5n_fast_mass.hpp:9-28`): FP64 sum in lane order `0..9`, FP64 budget `(total - kept + dw) * 1000.0 <= total * double(permille)`, min keep `6`, rightmost-tie drop via highest-bit smear (`pref |= pref >> {1,2,4,8}; __popc(pref) - 1u`), dropped `mw = 0.0f`, FP64 renormalization `total / kept`.
   - Live lanes compact densely in pick order via `idx = __popc(keep & ((1u << l) - 1u))` (`item.expert = uint32_t(r.ids[l])`, `item.ntok = 1`, `item.tok[0] = 0`, `r.tokref[l] = item.pad[0] = idx`). Dropped lanes preserve `r.ids[l]`, store `r.w[l] = 0.0f`, and store `r.tokref[l] = 5120`. Lane `0` writes `r.nitems[0] = __popc(keep)`.
   - `tmp/quick.asm` confirms `global_store_dword` of `r.w[l]` (`0x23c0`) -> same-lane `global_load_dword` (`0x23e4`) -> `s_waitcnt vmcnt(0)` (`0x2404`) before `prune_tail_wave`, and `global_load_dword` of `r.ids[l]` (`0x26f4`) -> `s_waitcnt vmcnt(0)` (`0x2704`) before writing `item.{expert,ntok,tok[0],pad[0]}`.

3. **`exact_anchor`:**
   - Production (`!M5N_FAST_BENCH`): `tail_permille = M5N_TURBO_MAX` (`80|100`), `exact_anchor = false` (`constexpr`, `vj_m5n_engine.cpp:600-601`).
   - Bench (`M5N_FAST_BENCH`): `tail_permille = 0`, `exact_anchor = false` by default (`597-598`). `m5n_fast_bench.inc:44-53` restricts `budget` to `{0, 80, 100}`, `anchor` to `{0, 1}`, rejects `anchor && !budget`, calls `e.drop_recorded(); e.flush();`, and includes `tail_permille` and `exact_anchor` in the greedy transcript cache key (`170-171`).
   - `tail_rows()` (`vj_m5n_engine.cpp:606-616`) checks `lane_rows.runs && lane_rows.m == M && M >= 1 && M <= 30`, clears bit `lane_rows.run[j] & 255u` (first row of each contiguous chat run) when `exact_anchor` is true, and dies if `first >= M`. Anchored rows receive `cap = 0` (`keep = 1023u`) in both `vj_m5n_direct_route` (`342`) and `vj_m5n_tail_pick` (`248`). When `single && exact_anchor`, `drops == 0` so `s.quick_row` runs unpruned.

4. **Production / bench matching flags & ABI:**
   - `build_engine.sh:172-182` enforces `M5N_TURBO_MAX` in `{0, 80, 100}` and requires `M5N_INT8_ROWS=1` (and `M5N_PACKED=1`).
   - `B/host` + `B/path-c/rebuild` match `build_engine.sh`'s host defines (`M5N_LONG_SWARM`, `M5N_TEN`, `M5N_WIDE30`, `M5N_RADIX`, `M5N_PACKED`, `M5N_LOAD_SSE2`, `M5N_FAST_ARENA`, `M5N_WAVE_SPLIT`, `M5N_FUSED_ROWS`, `M5N_INT8_ROWS=1`, `M5N_STACKED_SELECT`, `M5N_PACKED_SCORE`, `M5N_SCORE_COARSE=2`, `M5N_SCORE_FINE=1`, `M5N_FULL_CHUNK`, `M5N_TURBO_MAX=80|100`), with bench adding only `-DM5N_FAST_BENCH -DM5N_TAGS`.
   - `build_engine.sh:188-191` builds `tail`, `tailpick`, `tailgroup4`, `tailgroup8`, `tailquick` with `--max-vgpr 40` and `compact_abi.txt` (`vj_m5n_direct_route=72`, `vj_m5n_tail_pick=72`, `vj_m5n_tail_group=48`, `vj_m5n_tail_quick=576`), matching all kernel/host `static_assert`s.
   - Recursive `#include` scan of `vj_m5n_quick_row.hip` confirmed the flags omitted from `tailquick` relative to `quick` (`-DM5N_RADIX -DM5N_LOAD_SSE2 -DM5N_FAST_ARENA -DM5N_WAVE_SPLIT -DM5N_WIDE_PART=1`) have no effect (`M5N_WIDE_PART` is only tested for `== 2` at `vj_m5n_moe_m_body.hiph:51`).

5. **Bounds, grouping, stale rows, cross-slot leaks, and barriers:**
   - `M <= 16` (`vj_m5n_direct_route`): `64 * std::max(M, 8u)` threads (`512..1024`), `528 * 4 = 2112` B LDS, waves `0..7` clear `info[0..511]` and write `info[512..527]`, max byte totals `160 <= 255`, `drops | (tail_permille << 16)` non-overlapping (`M <= 16`), virtual expert `512` emits `*r.nitems` via thread `i == 10`, `wave_readlane_u(i >> 6, 0u)` keeps `row` uniform.
   - `M == 17` vs `M == 18..30`: `s.tail_group[M > 17]`, `s.xup[M > 17]`, `s.row_down[M > 17]`, and LDS `1584u * (M > 17 ? 8u : 4u)` agree across the G=4/G=8 boundary (`vj_m5n_engine.cpp:2343-2348,2547,2589`). `vj_m5n_tail_group` fits counts/prefixes `<= 300 < 1024` in 10-bit fields and `div10_fast(fi)` is exact for `fi <= 299 < 1024`; byte slots `((h >> 1) << 2) + (h & 1u)` match `vj_m5n_compact.hip:232`.
   - Stale rows / cross-slot leaks: every MoE layer overwrites `s.tokref[0..10*M-1]`, `s.items[0..nitems-1]`, and `s.nitems[0]`; `compact_up`/`compact_down` gate on `item >= arg.nitems[0]`; `reduce_row` reads only `t < M`, `k < 10`; dropped edges always read dedicated `mpart[5120]`; `reading_prompt` and `draft` (`!draft`) exclude pruning; `use_int8 == false` (`transport q8`) returns `0` from `tail_rows()`.
   - Barriers: `tail_quick` uses `!select && !replay_gdp`; `tail_direct` and `tail_pick` follow the stage barrier after `t0`; `tail_group` uses `!(gdp && !replay_gdp)` (waiting directly on `tail_pick` when `recur` does not run, or sharing `recur`'s barrier on disjoint buffers); `stage2` / `xup` enforce `barrier = true` before `compact_up`.

---

## Non-Blocking Notes (P2/P3 — No Action Required for Pass)

- **[P2] `P/tools/m5n/vj_m5n_engine.cpp:2512`:** `fused_route = drops ? M<=16 : (low_options & 2) && moe && M >= 2 && M <= 8;` ignores `low_options & 2 == 0` when `drops != 0` and routes non-`single` `M == 1` to `s.tail_direct` (512 threads, 2112 B LDS, expert-order items) instead of `s.tail_pick` + `s.tail_group[0]`. Both emit contract-valid compact records.
- **[P2] `P/tools/m5n/vj_m5n_engine.cpp:606-616`:** `tail_rows()` omits `!replay` and `lanes > 1`. Under `M5N_REPLAY=1` with `M >= 2`, pruning remains active (barrier at line `2547` correctly switches to `true` when `replay_gdp == true`). `lanes <= 1` is not entered on `record_rows` / `step_rows` paths.
- **[P2, pre-existing] `vj_m5n_row_i8.hiph` / `vj_m5n_row_mix.hiph` / `vj_m5n_ar.hiph`:** Non-finite abort sets only local `a.status` without publishing `a.seq`. Unchanged by Turbo-Max.
- **[P3, pre-existing] `P/ops/kernels/m5n/vj_m5n_route.hip:345`:** `atomicOr(info + id, 1u << row)` lacks `id < 512` guard for all-`kNone`/NaN logits (`id == 0x7fffffffu`), matching stock `route12`.
- **[P3] `P/ops/kernels/m5n/vj_m5n_mass.hiph:32,41`:** Negative/NaN weights fail closed (keep all 10) rather than throwing like `fast_mass::tail`.
- **[P3] `P/ops/kernels/m5n/vj_m5n_route.hip:275,297`:** `M5N_TAIL_GROUP` checks `p0.w[fi] == 0.f`; redirecting any naturally `0.0f`-weighted kept edge to `m5ntail::zero_ref` is arithmetically identical (`0.0f * 0.0f == 0.0f`).
- **[P3] `P/ops/kernels/m5n/vj_m5n_route.hip:399`:** `dst.pad[1]` is left uninitialized in `GROUPED12` (unused by `vj_m5n_compact.hip`).
- **[P3] `P/ops/kernels/m5n/vj_m5n_quick_row.hip:31-35`:** Wave-0 `r.w[l]` / `r.ids[l]` store-then-load round-trip is properly ordered for same-lane addresses on gfx906 (verified in `tmp/quick.asm`), though passing `mw` via registers would be cleaner.
- **[P3] `P/tools/m5n/build_engine.sh:191`:** `tailquick` omits five macros passed to `quick` (lines `194-196`); verified inert for `vj_m5n_quick_row.hip`.

---

## Proof Logs & Verification Rechecked

- **`B/path-c/bench/one.log` (`one.cpp`, `quick.hsaco` vs `stock/long20_quick.co`):** 9/9 `QUICK PASS` (captures `0, 1, 2`; caps `0, 80, 100`; live `10, 9, 9`; verifies exact `ids`, exact FP32 `w`, `zero_ref = 5120` for dropped edges, dense `item.pad[0]`, `nitems[0]`, and untouched `0x55` guard bytes).
- **`B/path-c/bench/sim*.log` (`mass.cpp`, `tail.hsaco` for `M <= 16`, `pick.hsaco` + `group4.hsaco` for `M = 17`, `pick.hsaco` + `group8.hsaco` for `M = 20,24,30`):** 65/65 `ROUTE PASS` across all 13 widths (`M = 1,2,3,4,6,8,10,12,16,17,20,24,30`), including:
  - `sim4.log`: 5/5 `ROUTE PASS` (`stock` 40/20, `tail8` 36/19, `tail10` 36/19, `anchor8` 37/19, `anchor10` 37/19).
  - `sim17.log`: 5/5 `ROUTE PASS` (`stock` 170/57, `tail8` 150/52, `tail10` 149/52, `anchor8` 156/56, `anchor10` 155/56).
  - `sim30.log`: 5/5 `ROUTE PASS` (`stock` 300/50, `tail8` 270/44, `tail10` 264/43, `anchor8` 280/47, `anchor10` 274/46).
  - `sim16.log`: 5/5 `ROUTE PASS` (`stock` 160/53, `tail8` 146/47, `tail10` 142/46, `anchor8` 150/49, `anchor10` 146/48).
- **`B/path-c/bench/selected.log` & `*.gate`:** Strict gate PASS (`<=40` VGPR, 0 scratch, 0 flat, 0 mul32, 0 bfe64) for all 5 kernels (`vj_m5n_direct_route` 38 VGPR, `vj_m5n_tail_pick` 36 VGPR, `vj_m5n_tail_group` G=4/G=8 18 VGPR / 2064 B LDS, `vj_m5n_tail_quick` 36 VGPR / 2864 B LDS). Note: `selected.log` flags `TERMINAL_DRAIN` on trailing fire-and-forget global stores at `s_endpgm` (no functional hazard).
- **`B/path-c/build-bench.log`:** Host build `rc=0` (only pre-existing warnings, incl. `vj_m5n_engine.cpp:4479`).
- **`B/path-c/poll-bench.log`:** `21 polls, 0 bad`.
- **`verified-build` extractions:** `bash "$B/verified-build" "ctalfinal objdump quick" ...` (`rc=0`) and `bash "$B/verified-build" "ctalfinal objdump tail" ...` (`rc=0`), outputs saved under `tmp/quick.asm` and `tmp/tail.asm`.
- Note: `one.log` and `sim*.log` are CPU / `irongate-sim` proofs of routing/planning only; GPU `screen` mode (testing `compact_up`/`compact_down` on card) is outside offline scope.
