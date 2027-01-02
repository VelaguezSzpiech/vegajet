# Raw Input Mapping — Track 4 Schedule Simulator (`s4plan`)

All raw inputs are read-only local files. No GPU, network, or external service was accessed. Source SHA-256 digests and byte sizes are verified on every `screen.py` run (unless `--skip-source-hash` is explicitly passed) and stored in [calibration.json](file:///srv/dev-bulk/builds/m5n/fast/agents/s4plan/calibration.json).

## 1. Source files and provenance

| File (read-only) | SHA-256 (prefix 16) | Bytes | Role in `extract_calibration.py` / `screen.py` | Status |
|---|---|---:|---|---|
| [sparse7.log](file:///srv/dev-bulk/builds/m5n/release/work/goal130/sparse7.log) | `3b1a101ecee0aaf4` | 2,585,519 | Primary W7 250K 10-lane step timings (`STEP`), draft batch timings (`d_ms`), wall anchors (`ARM wall`), and the 6 real calibration targets (`q8/turbo` × `K1_p0`, `K2_p0`, `K2_p5`). | **Measured** (W7, promoted base) |
| [lex8.log](file:///srv/dev-bulk/builds/m5n/release/work/goal130/lex8.log) | `9eaa079a6fe4c75b` | 1,689,647 | Additional W7-bank 250K `STEP` timings and `ARM wall` anchors (widens `M=8..30` sample coverage). | **Measured** (W7 bank) |
| [map9.log](file:///srv/dev-bulk/builds/m5n/release/work/goal130/map9.log) | `641e047701e2afb6` | 2,267,759 | Additional W7-bank 250K `STEP` timings and `ARM wall` anchors (widens `M=8..30` sample coverage). | **Measured** (W7 bank) |
| [merit.log](file:///srv/dev-bulk/builds/m5n/release/work/goal130/merit.log) | `148dead7ee7a1ab7` | 2,501,789 | Real per-round, per-lane `ODDS` traces (36,803 rows across 20 arms; `pol=5` arms provide complete 10-lane `d=0` `(margin, reach, hit)` sequences and observed `d=1` `(margin, reach, hit)` when fired). | **Measured** (W6; timing shift disclosed below) |
| [phase.log](file:///srv/dev-bulk/builds/m5n/release/work/goal130/checks/suffix/phase.log) | `c2a4872d02c43324` | 4,596 | Non-generative literal suffix replay counts (`L4`, `T2`, etc.: `offers`, `hits`, `offers_before_pos64`, `hits_before_pos64`) for `(1,1,0)`, `(1,2,5)`, `(3,1,0)`, `(3,2,5)`. | **Measured replay** (optimistic; see §4) |
| [scoreboard.md](file:///srv/dev-bulk/builds/m5n/release/work/goal130/deliver/scoreboard.md) | `7413fedcc5ca314b` | 2,888 | Provenance anchor confirming W7 (`sparse7.log`) is the promoted Q8/Turbo baseline (`side=1` Q8, `side=3` Turbo). | Provenance |
| [report.json](file:///srv/dev-bulk/builds/m5n/fast/wave-3/legacy/runs/protected3254e2a4/report.json) | *(see `calibration.json`)* | — | Golden 8/9/10 live functional regression summary (`~96–167` token prompts, recall/leak-free). | Functional context **only** (NOT mixed into 250K timings) |

## 2. Scheduler source files ported (read-only)

| Source file | Constants / logic ported into `screen.py` |
|---|---|
| [m5n_wide_sched.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_wide_sched.hpp) | `second_batch(active, eligible)` (`active < 9 \|\| eligible * 5 >= active * 4`), `INITIAL_PACKED_CURVE[0..30]`, `Curve::observe` (`0.12` EMA), `M5N_PACKED` fairness multiplier (`clamp(1 + 0.65 * (avg - rate), 0.60, 1.40)` at `active >= 9`), and single-launch `wide::select` prefix-constrained DP (`m <= 30`). |
| [m5n_lane_sched.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_lane_sched.hpp) | `LaneGate` linear-regression `row_ms()`, `row_cost()`, `worth_drafting()`, `drafted()`, `stepped()` (used at `C=8` where `active < 9` and optionally `gate=4`). |
| [m5n_lane_tiles.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_lane_tiles.hpp) | Verified 2..8-row tiling constraint (no 1-row tail; 9 -> 7+2). Physical row bound remains 30. |
| [m5n_fast_policy.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_fast_policy.hpp) | Context for `ChatSuffix` / `FastOdds` (note: track 4 10-lane engine uses `m5n_wide_sched.hpp` + `DraftGate`, not `M5N_FAST_ARENA` 4-lane planner). |
| [m5n_spec.hpp](file:///srv/dev/projects/m5n-fast/core/m5n_spec.hpp) | `DraftGate(fast=true)` edges `{0.5, 1, 1.5, 2, 3, 4, 6, 10}`, priors `{0.21, 0.34, 0.45, 0.45, 0.57, 0.66, 0.88, 0.97, 0.99}`, `0.995` EMA `learn()`. |
| [vj_m5n_lanes_abi.hpp](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_lanes_abi.hpp) | `M5N_WIDE30`: `kLaneMaxRows = 30`, `kLaneMaxLanes = 10`, `kDraftBatch = 10`. |
| [sweep.py](file:///srv/dev/projects/vegajet-ops/sweep.py) | CLI contract: `argv + specs`, one JSON object per stdout line with boolean `exact` and finite `cases` dict. |

## 3. Field-level log parsing rules

- **`ARMGO ctx side K pol`**: starts a cohort (`ctx=250007`, `side=1` Q8, `side=3` Turbo). Terminated by `CLOCKS`, `RECALL`, `Q8RECALL`, or end of file. Only complete 10-lane cohorts (`len(results) == 10`) are kept.
- **`STEP round active M made verify_ms draft_ms timestamp`**:
  - `active`: live lanes in the round (8..10 used for verify curve pooling; 10 used for `c10_*` targets).
  - `M`: physical verify rows (`<= 30` asserted on parse).
  - `made`: emitted tokens across all lanes in the round.
  - `verify_ms`: verifier elapsed time in ms.
  - `draft_ms`: draft elapsed time in ms (includes preceding commit's deferred KV append + `d=0` draft batch + optional `d=1` draft batch).
- **`LANE round lane end_pos keep k`**: lane commit record; used in target reconciliation.
- **`ODDS round lane k_fed d margin reach match`** (`merit.log` only):
  - `d=0`: raw top-1 logit margin `m0`, logged `DraftGate` reach `r0_logged`, binary target match `h0`.
  - `d=1`: raw margin `m1`, logged reach `r1_logged`, binary match `h1` (present only when `d=1` fired in `pol=5`).
- **`ARM wall rows=W ... wall=MS paused=0.0`** (`sparse7`/`lex8`/`map9`): unpaused wall anchors at `W in {10, 20, 30}`.
- **Phase split**: `early` = `round <= 38`, `late` = `round > 38` (matches [replay.py](file:///srv/dev-bulk/builds/m5n/release/work/goal130/checks/suffix/replay.py) `~pos 64`).
- **Score metric**: `ms_per_lane_tok = (sum(verify_ms + draft_ms) * C) / sum(yield)` (exact inverse of mean lane tok/s, matching `*.steps` `ms/token` column; compatible with `sweep.py --direction lower`).

## 4. Measured vs estimated / interpolated data (explicit disclosures)

| Component | Source | Exact / Measured vs Estimated |
|---|---|---|
| `verify_curves_ms[side][early][M]` | W7 `sparse7`+`lex8`+`map9` | **Measured** step medians where `n >= 3` (`q8`: M=14,15,17,18,20,23..30; `turbo`: M=14,15,20,27..30) and W7 `ARM wall` at M=10,20,30. Missing knots (e.g. M=16,19,21,22) are **piecewise-linearly interpolated** between adjacent measured W7 knots. |
| `verify_curves_ms[side][late][M]` | W7 `sparse7`+`lex8`+`map9` | **Measured** at M=14,15,20. For `late` M=21..30 (rarely reached late in W7), **estimated** as `early(M) + late_minus_early_delta` (`q8`: `+1.6844 ms`, `turbo`: `+1.7403 ms`). |
| `draft_timings_ms[side]` | W7 `sparse7.log` | `C=10`: **measured** medians (`d0_only`: q8 `0.8823 ms`, turbo `0.8793 ms`; `d0+d1`: q8 `1.4820 ms`, turbo `1.4924 ms`). `C=8`: `d0_only` **measured** with small sample (`q8 n=8: 0.7706 ms`, `turbo n=4: 0.7951 ms`); `d0+d1` **estimated** as `c8_d0_only + c10_marginal_d1`. |
| `C=10` `d=0` trace | `merit.log` (`pol=5`, W6) | **Measured** complete 160-round 10-lane `(m0, h0)` sequences for both Q8 and Turbo. Timing shift W6->W7 is recorded in `calibration.json["w6_vs_w7_verify_shift"]`. |
| `C=8` `d=0` trace | `merit.log` (`pol=5`, W6) | **Estimated**: NO dedicated 250K `C=8` wave exists under `R/work/goal130`. Uses deterministic first-8-lane subset of the real C=10 `merit.log` traces. At `C=8` baseline gate uses `LaneGate::row_cost()` (not `conf`), matching `m5n_wide_sched.hpp`. |
| `d=1` survival when `pol=5` did not log `d=1` | `merit.log` (`pol=5`) | **Estimated** via empirical Bayes pooling across phases within `r0` bin, shrunk (`weight=32`) toward conservative priors (`0.30` for `<0.80`, `0.35` for `0.80–0.90`, `0.50` for `0.90–0.95`, `0.60` for `>=0.95`). Unlogged `<0.80` capped at `0.35`. Every row discloses `d1_rows_observed_real` vs `d1_rows_estimated`. |
| `suffix=1` (`L4` / `T2`) | `checks/suffix/phase.log` | **Direct counts** for `(q8/turbo) × (K1_p0, K2_p5)` at `C=10, conf=0.80`. **Limitations**: (1) failed first-draft rows are unobserved (optimistic zero cost on misses); (2) CPU suffix search & append assumed free; (3) non-measured `(C, K, gate, conf)` combinations scale proportionally by `K=1`-accepted slots from the nearest measured base. |
| Golden 8..10 live sessions | `protected3254e2a4/report.json` | Functional parity only (`~96–167` token prompts; 8/9/10 all recalled & leak-free). Not used in 250K timing model. |

## 5. `screen.py` `estimates` tag glossary

- `c8_uses_deterministic_8_lane_subset_of_real_c10_merit_trace`
- `c8_baseline_gate_uses_lanegate_row_cost_not_conf_threshold`
- `c8_conf_mode_sweep_applies_conf_below_active9_hypothetical`
- `conf_swept_away_from_baseline_0.80`
- `d1_below_0.80_uses_empirical_conditional_survival_estimate`
- `d1_unlogged_outcomes_estimated(X/Y_selected_d1_rows)`
- `estimated_c8_d0_plus_c10_marginal_d1`
- `interpolated_or_estimated_verify_M(N_cells)`
- `suffix_L4_optimistic_failed_first_unobserved` / `suffix_T2_...`
- `suffix_L4_assumes_free_cpu_search_and_append`
- `suffix_scaled_from_<key>_c10_conf0.80` / `suffix_estimated_from_<key>`
