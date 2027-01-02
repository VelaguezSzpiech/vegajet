# Static Safety Review: `M5N_SWARM4` Host, Scheduler, and `swarm_strip8`

**VERDICT: FINDINGS (0 P0, 2 P1, 2 P2)**

Scope: offline read-only static audit of `P=/srv/dev/projects/m5n-fast` working-tree diff vs `459d1be0` (note: `git diff --cached 459d1be0` is empty; all changes are unstaged plus untracked files), `M5N_SWARM4` host/scheduler (`10` lanes × `250880`), production `-DM5N_SWARM4 -DM5N_CONCISE` (no `M5N_FAST_ARENA`), Turbo golden i8 `.co` (`M >= 9`), Track2 Max (`M5N_TURBO_MAX=100`, canonical M1, every target row 10%), and `M5N_SWARM4_BENCH`. No compiles, GPU access, network, or edits to `P`/`B`/`R` were performed. No performance claims or tuning suggestions.

---

## Findings

### P1-1: `block_ids` offset mismatch between `M5N_SWARM4` host and `P` kernel sources (build-path hazard)
- **Locations:**
  - `P/tools/m5n/vj_m5n_engine.cpp:1481-1486`
  - `P/ops/kernels/m5n/vj_m5n_packed_score.hip:94`
  - `P/ops/kernels/m5n/vj_m5n_lanes_large.hip:435`
  - `P/tools/m5n/build_engine.sh` (no `M5N_SWARM4` branch)
- **Evidence:**
  - Under `#ifdef M5N_SWARM4`, `coarse_scan` places `block_ids` at `s.score + M * 32768` floats (`M * 131072` bytes).
  - `llvm-objdump` on the overlaid golden `.co` files from `R/work/n32sparse` (in `B/swarm4/stage-q8/`) confirms they match `M * 32768` floats:
    - `long20_vj_m5n_r30_7.co` (`vj_m5n_block_score`): `s_lshl_b64 s[0:1], s[0:1], 17` (`<< 17` bytes = `32768` floats).
    - `long20_vj_m5n_packed_score_fine.co` (`vj_m5n_packed_score`): `s_lshl_b32 s2, s2, 15; s_lshl_b64 s[8:9], s[2:3], 2` (`<< 17` bytes).
    - `long20_vj_m5n_packed_score_coarse.co`: `s_lshl_b32 s0, s0, 15` (`<< 17` bytes).
  - At `ctx_rows == 250880`, coarse `cols = std::max(32768u, ((last/8 + 128) & ~127u)) = 32768` and fine `cols = 2048 * 8 = 16384`, so `[0, M*32768)` and `[M*32768, M*34816)` do not overlap inside `s.score` (allocated as `C * (ctx_rows + 16896)` floats at `vj_m5n_engine.cpp:1096`).
- **Issue:** `P/ops/kernels/m5n/vj_m5n_packed_score.hip:94` and `P/ops/kernels/m5n/vj_m5n_lanes_large.hip:435` still hardcode `M * 131072` floats with no `#ifdef M5N_SWARM4`. Compiling those kernels from `P` with `-DM5N_SWARM4` without the `B/swarm4/rebuild` overlay of `R/work/n32sparse/*.co` causes a 4× offset mismatch (silent garbage `block_ids` in fine attention). Additionally, `coarse_scan` has no runtime assertion that `cols <= 32768` under `M5N_SWARM4` (safe at `250880`, would overwrite `block_ids` past `261120`).
- **Action:** Either gate `block_ids` in `vj_m5n_packed_score.hip:94` and `vj_m5n_lanes_large.hip:435` (and add a `M5N_SWARM4` guard/check in `build_engine.sh`), and assert `cols <= 32768` under `#ifdef M5N_SWARM4` before `coarse_scan` writes `s.score`.

### P1-2: `golden_transport()` bypasses `vm::row8::use_rows(block, ...)` and routes MTP draft block `-1` through INT8 exchange at `M = 9, 10`
- **Locations:**
  - `P/tools/m5n/vj_m5n_engine.cpp:552-562`
  - `P/tools/m5n/vj_m5n_engine.cpp:456`, `P/ops/kernels/m5n/vj_m5n_lanes_abi.hpp:38`
  - `P/tools/m5n/m5n_spec_engine.inc:249-260`
  - `P/ops/kernels/m5n/vj_m5n_row_codec.hpp:9-13` (invariant from commit `8c060617`)
- **Evidence:**
  - `kDraftLanes = vm::kDraftBatch = 10`. With `lanes = 10` and `active.size() >= 9`, `draft_lanes` calls `run_draft(pos)` → `run_block(-1, "")` with `lane_step = true` and `M = 9` or `10`.
  - Under `#ifdef M5N_SWARM4`, `row_exchange(int block)` returns early when `golden_transport()` is true:
    `return kCompact && lanes>1 && M>=9 && M<=vm::kLaneMaxRows && fast_m() && cells && half && merged();`
    without checking `block >= 0`.
  - In Turbo (`-DM5N_SWARM4 -DM5N_INT8_ROWS=1`, no `M5N_TURBO_MAX`) and in `M5N_SWARM4_BENCH` for `arm == "turbo"` / `"turbo0"`, `golden_transport()` is `true`. Therefore MTP block `-1` runs through `n32sparse-i8` `row_mix_i8`/`i8down4` and `latent_i8` (INT8 transport) at `M = 9, 10`, whereas `M <= 8` uses FP16 and Track2 Max (`M5N_TURBO_MAX=100`, `golden_transport() == false`) isolates `block == -1` to FP16 at every width.
  - No cell-bank aliasing or `M <= 4` trap (`vj_m5n_engine.cpp:2474`) fires at `M = 9, 10`, and `path-a/turbo/long20_vj_m5n_latent_i8.co` is byte-identical to `R/work/n32sparse-i8/long20_vj_m5n_latent_i8.co` (`sha256` prefix `09057ecb9164e436`, static LDS `68`, kernarg `320`). However, this violates the documented contract in `vj_m5n_row_codec.hpp:9-13` (*"Block -1 is the MTP draft block. Keep its narrow FP16-only latent protocol outside the full-row cell bank even if an INT8 target is loaded."*).
- **Action:** Guard line 557 with `block >= 0 &&` if native FP16 draft isolation is required at all widths (matching `8c060617`), or explicitly document in `vj_m5n_engine.cpp:556` and `vj_m5n_row_codec.hpp` that golden Turbo intentionally exchanges MTP drafts in INT8 at `M = 9, 10`.

### P2-1: `swarm_strip` dispatch guard omits `!up`
- **Location:** `P/tools/m5n/vj_m5n_engine.cpp:2002-2021`
- **Issue:** Unlike `fold_down` (line 1995) and `open_strip` (line 2045), the `swarm_strip` branch does not check `!up`, and `swarm_strip8` does not run `s.ep` or apply `kSegCrelu2`/`kSegQ8Out`. Currently safe because `gate_wgs`/`router_wgs` callers (`mixer_and_routed_fast`) do not set `up`.
- **Action:** Add `!up` to the `swarm_strip` condition at `vj_m5n_engine.cpp:2013`.

### P2-2: Unstaged working tree / `m5n_swarm_bench.inc` hygiene
- **Locations:**
  - `P` git index vs working tree (`m5n_heat.hpp`, `m5n_lane_sched.hpp`, `m5n_wide_sched.hpp`, `vj_m5n_engine.cpp`, untracked `tools/m5n/m5n_swarm_dispatch.hpp`, `tools/m5n/m5n_swarm_table.hpp`, `ops/kernels/m5n/vj_m5n_swarm_strip8.hip`, `tools/m5n/m5n_swarm_bench.inc`; pre-existing symlink `ops/ops -> /srv/dev/projects/m5n-fast/ops`).
  - `P/tools/m5n/m5n_swarm_bench.inc:51,153-155`
  - `P/tools/m5n/vj_m5n_engine.cpp:4357`
- **Issues:**
  - `git diff --cached 459d1be0` is empty; changes are unstaged in the working tree.
  - `m5n_swarm_bench.inc:153-155` handles `op == "native"` by slicing `test[i].ids.begin() + Engine::boundary` without checking `prefix == Engine::boundary` (unlike `teacher`/`step`/`tags`). Running `native` after `short` would append the 250K tail to the 8160-token prefix.
  - `shorten()` at line 51 mutates `use_int8`/`tail_permille`/`low_options`/`swarm_upgrade` until the next `variant` record resets them.
  - `be.decode_start` (`vj_m5n_engine.cpp:4357`, inherited from `M5N_FAST_BENCH`) is a single shared timestamp overwritten on each lane's prefill completion.

---

## Verified Clean Areas

- **Attention / `long_score` regroup:** `m5n_swarm_table.hpp` `long_score(m, n)` maps `(10,2)->4`, `(20,4)->8`, `(20,5)->10`, `(30,5)->10` sub-runs (all `<= kLaneRuns = 10` and `<= 3` rows per group). `packed_score[0]` (`SCORE_SPLIT=2, SCORE_KEYS=64`) handles `fine=1` (`a.pos=1`) via `score_rows<1>` with `cols=16384` (multiple of `64`). `stacked_select` handles `nmax = 32768` and `16384`.
- **MTP offsets & ring:** `ring = 2048`, `pitch = 4096`, `dwindow = 128`, `live_bytes = 2048 * kKvRow`. `s.mtp.kv`/`ikey` allocated for `pitch * lanes`; `s.mtp_cache` for `(lanes + 1) * live_bytes`. `lane_step` masks draft positions to `ring - 1`; `append_lanes` writes `w.lane * pitch + w.pos % ring` within bounds; `recent_ids` wraps `(base + j) & 2047u` for `w = 128`. Target `kCtxCap = 250880 * 10 = 2,508,800` (no `M5N_FAST_ARENA`).
- **Active LoRA (`M5N_CONCISE`) `M > 12` & boundary rollback:** `concise::max_rows = 30`, `sizeof(LowA) == 48`, `sizeof(LowB) == 160` (`float scale[30]`), `c.z = 30 * 64`, `c.head = 30 * D`. `vj_m5n_low_a`, `vj_m5n_low_b`, and `vj_m5n_low_head` index `t = blockIdx.y` up to `M = 30` with no 12-row limit. `vj_m5n_low_head` writes `3456`-byte Q8 rows with half-rounded float scales matching `kQ8Row`/`store_q8_lane`. `concise::State::scan` discards rejected suffixes across delimiters `34`/`35`/`2` via `c.history.resize(i+1); c.history.push_back(inside)`. `step_rows` clears `thoughts.active` after `record_rows` and disables `ahead` while `thoughts.enabled`. `prefill`, `result`, and `m5n_swarm_bench.inc:restore()` reset `thoughts.start(lane, 0, 0)` cleanly. `long20_concise.co` is present in `path-a/{q8,turbo,turbo-max}` and `swarm4/stage-{q8,bench}`.
- **Widths / suffix:** Under `-DM5N_SWARM4` (no `M5N_FAST_ARENA`), `kLaneDraftLimit = 5`, `kLaneSuffixLimit = 12`, `proposal_limit = 12`, and `LaneResult::{k_hist, tried, hit}` are sized `13, 12, 12`. `ChatSuffix::propose` (`wide = false`) caps `c.depth <= FastPolicy::fed - 1 = 5 < 12`, resets on `ids.size() == 1`, and catches up after `skip` rounds. `wide::select` has `split = false` at `kLaneMaxRows == 30` and enforces `plan.rows <= 30`. `swarm_policy = short_draft{true, 1, .80}` limits non-suffix MTP depth to `1` for `active.size() >= 8` and uses confidence `0.80` for `active.size() >= 9`.
- **Cache:** `clone_prefix` uses `clone_stride = ctx_rows`, copies `kv`/`ikey` for `n` rows, `cache_slot` (slot `lanes` for ancestor), and `mtp_cache` (`live_bytes`). `shorten()` uses `prefix = 8160` (`ids.size() = 8161`, matching checkpoint), calls `anchor(0)` and `clone_prefix` for lanes `1..9`; `restore()` restores all 10 lanes from slot `lanes` after `drop_recorded()`, `flush()`, and `set_lane(0)`.
- **Transport `.co` LDS / kernarg / cell layouts:**
  - `R/work/n32sparse-i8/long20_vj_m5n_row_mix_i8.co`: static LDS `196`, kernarg `280`, VGPR `47` (disassembly matches `row8::Exchange<1024>` protocol).
  - `R/work/n32sparse-i8/long20_vj_m5n_i8down{4,8}.co`: static LDS `6532` / `12868`, kernarg `352`, matches `scratch = 0u` under `golden_transport()`.
  - `B/path-a/turbo{,-max}/long20_vj_m5n_i8down{4,8}.co`: static LDS `208`, kernarg `352`, matches `scratch = 1584u * (M > 17 ? 8u : 4u)` when `golden_transport()` is false.
  - `R/work/n32sparse/long20_vj_m5n_row_mix.co` (`132`, `280`) and `rowdown{4,8}.co` (`6468` / `12804`, `352`) match `scratch = 0u` for control paths.
  - `long20_vj_m5n_latent_i8.co` is identical across `n32sparse-i8`, `path-a/turbo`, and `path-a/turbo-max` (`09057ecb9164e436`, LDS `68`, kernarg `320`).
  - `row_layout()` and `l_lat` stay strictly `< cell_layouts` in all build variants; `clear_cells()` drains queues, zeroes `s.cells`, and resets `used`/`used_done` on every `variant` switch.
- **`swarm_strip8` and `collapse_ep`:**
  - `B/swarm4/stage-q8/long20_swarm_strip.co`: static LDS `0`, kernarg `640` (`GemvSetFastKA`), VGPR `39`, SGPR `72`, private `0`. Dynamic LDS `20480` bytes matches `L[r * 512 + tid]` (`r = 0..9`, `tid = 0..511`), `router8` (`<= 8192`), and `gate_logits_stage` (`L[0..19]`, `L[32..51]`). Even `gate.nh` keeps `first` and `__syncthreads()` counts identical across both halves. `router8` covers `m = 10, 30` and all `512` rows. Packed weight layout matches `ops/kernels/m5n/vj_m5n_strip.hip`. `m0 = blockIdx.y * 10` covers `m = 10` and `m = 30`.
  - `ops/kernels/m5n/vj_m5n_collapse_ep.hip`: valid for `m = 10, 20, 30` and `n = 1344, 1376, 4096` (multiples of `32`; `s.tmp` size `30 * 4 * 87392` floats exceeds max `30 * 4096 * 8 = 983,040`).
- **Track2 Max (`M5N_TURBO_MAX=100`):** `low_options = 256` enables canonical M1 (`canonical_row()` true when `lanes > 1 && !replay`). `golden_transport()` is `false`, so `row_exchange` uses `vm::row8::use_rows` (`block >= 0`). `tail_rows()` returns `(1u << M) - 1u` with `exact_anchor = false`, applying the 10% cap to every target row including `M = 1`.

---

## Verification Performed (read-only, CPU only)
- `git -C /srv/dev/projects/m5n-fast status -s`, `diff --cached --stat 459d1be0`, `diff 459d1be0`
- Inspected `m5n_swarm_dispatch.hpp`, `m5n_swarm_table.hpp`, `m5n_swarm_bench.inc`, `vj_m5n_swarm_strip8.hip`, `vj_m5n_strip.hip`, `vj_m5n_wide8.hip`, `vj_m5n_collapse_ep.hip`, `vj_m5n_concise.{hpp,inc,hip}`, `vj_m5n_concise_abi.hpp`, `vj_m5n_packed_score.hip`, `vj_m5n_stacked_select.hip`, `vj_m5n_lanes_large.hip`, `vj_m5n_running.hip`, `vj_m5n_row_codec.hpp`, `vj_m5n_row_mix.hip`, `vj_m5n_compact.hip`, `vj_m5n_latent_i8.hip`, `vj_m5n_row_i8.hiph`, `vj_m5n_row_i8_mix.hiph`, `vj_m5n_gdp_stage.hiph`, `vj_m5n_gemv_m_body.hiph`, `m5n_lane_sched.hpp`, `m5n_wide_sched.hpp`, `m5n_fast_policy.hpp`, `m5n_retained.inc`, `m5n_spec_engine.inc`, `build_engine.sh`, and `vj_m5n_engine.cpp`
- Inspected `B/swarm4/{rebuild,host,hostpatch.py,score.check,build-q8.log,build-bench.log}` and `stage-{q8,bench}` listings
- Disassembled `r30_7.co`, `packed_score_coarse.co`, `packed_score_fine.co`, `row_mix_i8.co`, and `i8down4.co` with `llvm-objdump`
- Decoded AMDGPU msgpack ELF notes (`.group_segment_fixed_size`, `.kernarg_segment_size`, `.vgpr_count`, `.sgpr_count`, `.private_segment_fixed_size`) and SHA-256 digests for `n32sparse`, `n32sparse-i8`, `path-a/turbo`, `path-a/turbo-max`, and `stage-q8` `.co` files
- Checked commit `8c060617` (`row8::use_rows` contract)
