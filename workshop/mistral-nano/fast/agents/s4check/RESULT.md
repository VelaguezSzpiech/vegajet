# Independent Re-Review: `M5N_SWARM4` Host Safety, `s4audit` P1s, and Updated Diff vs `459d1be0`

**VERDICT: PASS (0 P0, 0 P1, 0 P2 code blockers)**

> Offline read-only re-review (`VJ_ALLOW_GPU=0`, CPU only). No compiles, GPU access, `gpuq`, network, subagents, or edits to `P`, `B`, or `R`. No performance claims or timing speculation.

**Pending non-code staging items (tracked outside this verdict):**
- `P/tools/m5n/build_swarm_stage.sh` does not exist yet (explicitly pending; mirrors `B/swarm4/rebuild`).
- `B/swarm4/stage-q8/vj_m5n_engine` (mtime `2026-12-29 03:32:13`) predates the `03:37:24` edits to `P` (`vj_m5n_engine.cpp`, `m5n_swarm_table.hpp`, `vj_m5n_packed_score.hip`, `vj_m5n_lanes_large.hip`, `build_engine.sh`), and `stage-turbo` / `stage-turbo-max` have not yet been staged. `stage-bench/vj_m5n_engine` (`03:37:54`) is newer than all modified sources.
- Working tree in `P` remains unstaged vs `459d1be0` (`ops/ops` symlink pre-existing; new files untracked).

---

## Re-Review of `s4audit/RESULT.md` Findings

| ID | Status | Evidence |
| --- | --- | --- |
| **P1-1** (`block_ids` offset mismatch & missing `cols` bound) | **CLOSED** | `P/ops/kernels/m5n/vj_m5n_packed_score.hip:95-99` and `P/ops/kernels/m5n/vj_m5n_lanes_large.hip:435-439` now gate `M * 32768` under `#ifdef M5N_SWARM4` (else `M * 131072`). `P/tools/m5n/vj_m5n_engine.cpp:1532-1534` asserts `if (cols > 32768 \|\| budget != 2048) die("golden score pitch mismatch");`. `P/tools/m5n/build_engine.sh:17-20` exits `2` if `M5N_SWARM4 != 0` and points to `build_swarm_stage.sh`. |
| **P1-2** (`golden_transport()` routing MTP block `-1` through INT8 at `M=9,10`) | **CLOSED** | `P/tools/m5n/vj_m5n_engine.cpp:662-670` restricts `golden_transport()` to `#ifdef M5N_SWARM4_BENCH`: `return use_int8 && !swarm_upgrade;` (else `return false;`). `B/swarm4/rebuild` no longer overlays `n32sparse-i8` onto `turbo`; it copies `n32sparse-i8` only as `long20_golden_{mix,down4,down8}.co` for `bench`. Thus only the archived `turbo0` control arm uses golden exact semantics (including INT8 MTP draft at `M=9,10`, `scratch=0u`); staged `turbo`, `turbo-max`, and bench `turbo`/`max` arms all evaluate `golden_transport()==false` and isolate block `-1` to FP16 via `vm::row8::use_rows`. |
| **P2-1** (`swarm_strip` missing `!up`) | **CLOSED** | `P/tools/m5n/vj_m5n_engine.cpp:2006` now requires `!up`. |
| **P2-2** (`m5n_swarm_bench.inc` `native` & `shorten()` state, `decode_start`) | **CLOSED** | `P/tools/m5n/m5n_swarm_bench.inc:153` enforces `if (op == "native" && prefix != Engine::boundary) die("native requires original context");`. Line 110 clears `arm` after `short` and line 127 rejects `measure` while `arm.empty()`. `vj_m5n_engine.cpp:4376-4377` documents `decode_start` as the shared cohort decode start (final prefill completion). |

---

## Verified Safety Areas (Diff vs `459d1be0` + `B/swarm4/*`)

- **Turbo0 vs staged Turbo / Turbo-Max isolation:**
  - `m5n_swarm_bench.inc:117-122` sets:
    - `base`: `swarm_upgrade=false, low_options=0, use_int8=false, tail_permille=0, golden_transport()=false`
    - `q8`: `swarm_upgrade=true, low_options=256, use_int8=false, tail_permille=0, golden_transport()=false`
    - `turbo0`: `swarm_upgrade=false, low_options=0, use_int8=true, tail_permille=0, golden_transport()=true` (uses `s.golden_mix` / `s.golden_down[M>17]`, `scratch=0u`, matches `R/work/n32sparse-i8`)
    - `turbo`: `swarm_upgrade=true, low_options=256, use_int8=true, tail_permille=0, golden_transport()=false` (Track2 target-only `s.row_mix` / `s.row_down[M>17]`, `scratch=1584u*(M>17?8u:4u)`)
    - `max`: same as `turbo` with `tail_permille=100, exact_anchor=false` (canonical M1 via `low_options=256`, every target row 10% cap; `draft` sets `drops=0u` at `vj_m5n_engine.cpp:2639`).
  - Cell layouts remain disjoint: `cell_layouts = kLaneCellClasses + 2*30 + 22` in `bench`; `row_layout()` and `l_lat` do not alias; `clear_cells()` drains queues, zeroes `s.cells`, and resets `used`/`used_done` on every `variant` switch and in `shorten()`.
  - `B/swarm4/rebuild` matches this split (`q8` -> `path-a/q8`, `turbo` -> `path-a/turbo`, `turbo-max` -> `path-a/turbo-max`, `bench` -> `path-a/turbo-max` + `n32sparse` control + `n32sparse-i8` golden overlays; all get `n32sparse` score kernels and `long20_swarm_strip.co`).
- **10 private slots & 250K prefix/copies:**
  - Without `M5N_FAST_ARENA`, `kLaneMaxRows=30`, `kLaneMaxLanes=10`, `kDraftBatch=10`, `kLaneRuns=10`, `kPositionBits=20` (`kPositionMask=1048575`), `kCtxCap=250880*10=2508800`, `ctx_rows=250880`.
  - `b.kv`/`b.ikey` allocated for `kCtxCap`, `s.mtp.kv`/`ikey` for `pitch*lanes` (`pitch=4096`, `ring=2048`), `s.cache_slot` for `(lanes + 1) * slot_bytes` (slot `lanes` for `common`), `s.mtp_cache` for `(lanes + 1) * live_bytes`.
  - `clone_prefix` uses `clone_stride=ctx_rows` and copies `kv`/`ikey`, `cache_slot`, and `mtp_cache`. `restore()` in `m5n_swarm_bench.inc` copies slot `lanes` back to slots `0..9`, resets `e.resident[l]=e.common`, and resets `e.thoughts.start(l,0,0)`.
  - `valid_row(l,p)` checks `l<lanes && p<ctx_rows`; `m5n_swarm_bench.inc:162` enforces `q.ids.size() + count <= e.ctx_rows`.
- **8K `shorten()`:**
  - `m5n_swarm_bench.inc:44-61` requires `prefix==Engine::boundary` (`249984`), calls `drop_recorded()`, `clear_cells()`, clears `resident`/`common`/`resting`, resets arm flags, sets `prefix=8160`, prefills `8161` tokens (`checkpoint = (8160/32)*32 = 8160`), calls `e.anchor(0)`, clones to lanes `1..9`, and clears `arm` so a `variant` record is mandatory before any subsequent `measure`.
  - `B/swarm4/live.plan` (253 lines, consistent with `plan.py`): single `short` at line 160 followed immediately by `variant direct base`; neither `turbo0` nor `native` appears after `short`.
- **Heat controls:**
  - `P/tools/m5n/m5n_heat.hpp:50-53` enables `$HOME/local-ai/run/vrmem1` under `M5N_SWARM4` (with `stamp >= now-4 && stamp <= now+1`, hot at `v>=122` / `j>=lim_.junction` / `m>=lim_.hbm` / unreadable, resume at `v<=116` / `j<=lim_.junction_ok` / `m<=lim_.hbm_ok`).
  - `stay_cool()` and `m5n_swarm_bench.inc:cool()` bound wait loops to `120000` ms and call `die(...)` on timeout or unreadable sensors.
- **Draft rollback & suffix:**
  - `m5n_wide_sched.hpp:250-254` calls `ChatSuffix::propose` with default `wide=false`, capping `cap = FastPolicy::fed = 6` (`c.depth <= 5`, preserving `p-2, p-1, p` in the 8-slot GDP ring even on full rejection). `kLaneSuffixLimit=12`, `proposal_limit=12`, `k_hist`/`tried`/`hit` sized `13, 12, 12`.
  - `short_draft{true, 1, .80}` limits non-suffix MTP depth to `1` for `active.size() >= 8` and uses confidence `0.80` for `active.size() >= 9`.
  - `commit()` sets `c.drafted = c.depth > 0 && !c.suffix && !c.continued`, appends `i = c.drafted .. c.keep - 1`, and advances `e.lane_prev[c.lane]` to `e.hidden(c.first + c.keep - 1)`.
- **Changed `conv_parallel`, `latent_row`, `recur64` (including `M > 12`), and loader bounds:**
  - `P/tools/m5n/m5n_swarm_table.hpp` (generated by `B/swarm4/dispatch.py`, `dispatch.log`: `PASS 37 per-regime/M/N choices`):
    - `conv_parallel`: `(10,8), (20,8), (30,8)`
    - `latent_row`: `(10,768), (20,768), (30,768)` (only dispatched when `!use_int8`)
    - `recur64`: `(30,8)` (matches `other4.log` where `M=10,20` are `DROP`)
    - `gdp_strip`: `(10,6144)`, `router_strip`: `(10,2944), (30,2944)`, `fuse_activation`: `M in {10,20,30}, N in {1344,1376,4096}`, `long_score`: `(10,2), (20,4), (20,5), (30,5)`.
  - `vj_m5n_engine.cpp:2599-2606` enforces `swarm_upgrade && gdp && !replay_gdp && nh==8 && b.q.packed && lane_rows.runs==10` and uniform `(lane_rows.run[j]>>8)*10u==M` before enabling `conv_parallel` or `recur64`. So at `M=10, 20, 30`, per-run length is strictly `m=1, 2, 3` (`<=5`, zero prefix barrier in `conv_parallel`, single chunk `chunk<=3` in `recur64`).
  - `s.rec` holds `C * 8 * 720` floats (`>=172800` at `C>=30`), exceeding `30 * 8 * 4 + 30 * 8 * 704 = 169920` floats. `conv_parallel` (`stageone`) and `recur_lanes` / `recur64` (`recur`) share the identical `a.rec` layout (`ab` then `norm`).
  - `latent_row` (`vj_m5n_up_lat_fast_m4`, unused template param `MM=4`) runs grid `M in {10,20,30}`: `ar_cells<3>` tile index `< 30 <= kExchangeTiles`, `x_row = 4*M + t <= 149 < 150` (`s.u` has `C * (3072 + 768) >= 150 * 768` floats), `tokref`/`rw` sized `C*40`/`C*10`, `hid2`/`fxq`/`fxd` sized for `C`/`fast_rows() >= 30`.
  - `swarm_strip8` math at `M=10, 30`: `a.router_wgs` is `128 * ((m+7)/8)` (`256`, `512`), halved to `128`, `256` (`first=(b>>6)*8u` covers rows `0..9` / `0..29` across 64 WGs of 8 router rows = `512`); `a.gate_wgs` is `8 * ((m+3)/4)` (even), halved cleanly.
  - `block_budget(b)` returns `2048` under `M5N_SWARM4` (no `M5N_FAST_ARENA`/`M5N_FAST_BENCH`); at `ctx_rows=250880`, coarse `cols=32768` and fine `cols=16384`, disjoint from `block_ids` at `s.score + M*32768`.
  - `B/swarm4/host` matches `M5N_SWARM4` ABI flags (`-DM5N_LONG_SWARM -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_PACKED -DM5N_LOAD_SSE2 -DM5N_SWARM4 -DM5N_WAVE_SPLIT -DM5N_FUSED_ROWS -DM5N_STACKED_SELECT -DM5N_PACKED_SCORE -DM5N_SCORE_COARSE=2 -DM5N_SCORE_FINE=1 -DM5N_FULL_CHUNK`).
  - `stage-q8` (`152` files) and `stage-bench` (`164` files = `+12` for `latent_i8`, `row_mix_i8`, `i8down{4,8}`, `golden_{mix,down4,down8}`, `tail`, `tailpick`, `tailgroup{4,8}`, `tailquick`) pass `sha256sum -c --quiet SHA256SUMS` and `poll_check.py` (`21 polls, 0 bad`).
  - AMDGPU ELF note checks confirm expected symbol names, kernarg sizes, static LDS, VGPR counts, and `private_segment_fixed_size=0` for all key staged `.co` files (`stageone`: `568/16/22`, `recur`: `568/2048/39`, `lowlat`: `320/48/39`, `swarm_strip`: `640/0/39`, `concise`: `48,160,160/0/19,20,24`, `collapse_ep`: `640/0/11`, `golden_mix`: `280/196/47`, `golden_down{4,8}`: `352/6532,12868/47`, `row_mix_i8`: `280/196/38`, `i8down{4,8}`: `352/208/39`, `row_mix`: `280/132/47`, `rowdown{4,8}`: `352/6468,12804/47`, `latent_i8`: `320/68/24`, `r30_7`: `216,32/544,0/20,6`, `packed_score_{coarse,fine}`: `216/1632/35,48`).

---

## Verification Performed (read-only, CPU only)
- Read `B/agents/s4audit/RESULT.md`, `B/swarm4/{rebuild,host,plan.py,live.plan,dispatch.py,second.py,dispatch.log,poll-q8.log,poll-bench.log}`, `B/swarm4/results/other4.log` (grep for gate lines), `B/swarm4/build-{q8,bench}.log` (warnings/errors only).
- Inspected `git -C P status --short`, `git -C P diff --stat 459d1be0`, full `git -C P diff 459d1be0`.
- Read `P/tools/m5n/{m5n_swarm_bench.inc,m5n_swarm_dispatch.hpp,m5n_swarm_table.hpp,m5n_heat.hpp,m5n_lane_sched.hpp,m5n_wide_sched.hpp,m5n_fast_policy.hpp,m5n_cache_engine.inc,m5n_retained.inc,m5n_spec_engine.inc,build_engine.sh}`, relevant ranges of `P/tools/m5n/vj_m5n_engine.cpp`, and `P/ops/kernels/m5n/{vj_m5n_swarm_strip8.hip,vj_m5n_conv_parallel.hip,vj_m5n_latent_row.hip,vj_m5n_recur64.hip,vj_m5n_packed_score.hip,vj_m5n_lanes_large.hip,vj_m5n_row_codec.hpp,vj_m5n_ar.hiph,vj_m5n_lanes_abi.hpp}` plus `P/ops/kernels/vj_m5n_gdp_abi.hpp`.
- Ran Python checks (no writes outside `s4check`): SHA-256 matrix across `path-a/{q8,turbo,turbo-max}`, `R/work/n32sparse{,-i8}`, `swarm4/stage-{q8,bench}`; `sha256sum -c` on `stage-q8`, `stage-bench`, `path-a/turbo`, `path-a/turbo-max`; AMDGPU msgpack ELF note parser on 19 staged `.co` files; `live.plan` invariant validator; file timestamp checks.
