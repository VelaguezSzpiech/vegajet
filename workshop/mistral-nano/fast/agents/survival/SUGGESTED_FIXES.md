# Suggested Fixes (Separate, Not Applied to Read-Only Source `P`)

All findings below are derived from independent offline CPU verification against `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, and `R=/srv/dev-bulk/builds/m5n/release`. None have been applied to `P`.

## 1. Remove Unnecessary 65536 `--draft-map` Gate on Full-Vocab W4 (`low_options & 4`)
- **Where:** `P/tools/m5n/m5n_spec_engine.inc:291`
- **Issue:** `if (low_options & 28) { if (n > 4 || draft_map.size() != 65536) die("draft head configuration"); ... }` rejects `low_options & 4` (W4 full-vocab 262144 projection) unless a 65536-row `--draft-map` is loaded, even though `low_options & 4` uses `s.draft_all`, `s.out.rows`, and returns `row` directly without indexing `draft_map`.
- **Suggested fix:** Check `draft_map.size() != 65536` only when `(low_options & 24) != 0` (i.e., W4 shortlist `8` or Q8 shortlist `16`), keeping `n > 4` for all `low_options & 28`.

## 2. Guard `d == 5` Bridge Heuristic with Rate Check (Instead of Unconditional `true`)
- **Where:** `P/tools/m5n/m5n_fast_planner.inc:94-100`
- **Issue:** When `calibrated && d >= kLaneDraftLimit`, `extend()` returns `active.size()==1 && c.limit==FastPolicy::max_depth && c.reach[d]>=.70 && c.margin[d-1]>=6 && launch[1]<.5` without checking expected throughput (`next.rate > base.rate`). In `public-mtp.jsonl`, `margin[4]>=6` fired for 29/114 reached `d=5` rows (20 reached `acc>=6`, 8 reached `acc>=7`), and with static priors `reach[5]>=0.70 & margin[4]>=6` fired only 1/114 times (0 reached `acc>=7`). At `launch[1]=0.499`, the heuristic barely breaks even (`r_buy_optimistic=0.4032` vs `r_stop=0.3986`) even under an optimistic constant `0.372` carry bonus.
- **Suggested fix:** Compare expected rate of buying the bridge (`next_tok / (cost.ms[6] + draft_ms + extra + launch[1])`) against stopping at `d=5`, and keep `launch[1] < 0.5` only as a sanity guard. (Note: under `W4full` measured delta `+0.277 ms` on top of `0.283 ms`, `launch[1]` naturally exceeds `0.500 ms` and disables the bridge.)

## 3. Avoid Allocating a Post-EOS Verify Row
- **Where:** `P/tools/m5n/m5n_fast_policy.hpp:73-77` and `P/tools/m5n/m5n_wide_sched.hpp:325`
- **Issue:** When a suffix or MTP draft predicts EOS at `c.in[d]`, `c.depth` includes that EOS token and `allocate()` can schedule `runs = d + 1` (feeding `in[d]` itself). Because `pred[d-1]` already emits EOS and verification stops on `is_eos(token)`, row `in[d]` is never committed if the EOS draft matches.
- **Suggested fix:** For `allocate()` only (keeping `c.depth` intact for bonus comparison/learn), consider capping `physical` at `d - 1` when `c.in[d]` is EOS (so `runs <= d`). Low priority; correctness is unaffected.

## 4. Guard Zero-Cost Denominator in `allocate()`
- **Where:** `P/tools/m5n/m5n_fast_planner.inc:33`
- **Issue:** `p.rate = p.tokens / (cost.ms[n] + draft_ms);` yields `+inf` (or `NaN` if `tokens == 0`) when an untimed curve or mock passes `cost.ms[n] == 0 && draft_ms == 0`.
- **Suggested fix:** Guard `const double denom = cost.ms[n] + draft_ms; p.rate = denom > 0.0 ? p.tokens / denom : p.tokens;`.

## 5. Seed `Planner::configure()` with Context-Appropriate Verify Curve (Reduce Warm-Start Lag)
- **Where:** `P/tools/m5n/m5n_fast_planner.inc:53-66` and `P/tools/m5n/m5n_wide_sched.hpp:209`
- **Issue:** `warm[0..3]` is always initialized from 8K prices (`solo_cal = {0,5.94,8.38,9.37,10.04,10.84,11.49}`), even at 250K (`idx2b` `mask/wide15`: M1=`6.463`, M2=`8.802`, M4=`11.086`, up to `+1.046 ms` higher than 8K cal) or 1M (`baseline`: M1=`9.020`, M6=`14.941`). With EMA `alpha = 0.12`, closing 90% of the 8K-to-1M gap at a single width takes **19 observations** per width.
- **Suggested fix:** Consider a faster initial EMA (e.g., `measured[n] ? 0.12 : 1.0`, matching the non-`M5N_PACKED` branch of `Curve::observe`) or context-bucketed warm tables for 8K / 250K / 1M (and re-calibrate once `mask/wide15` M3/M5/M6 and C2/C4 are measured).

## 6. Note on 65536 Shortlist Target Coverage vs `W4full`
- **Observation (data, not a bug):** On `B/public-mtp.jsonl` (recorded with `B/freq64.ids`), `100.00%` of draft tokens (`16065/16065`) and accepted hits (`3280/3280`) are in `freq64.ids`, while `target_in = 2153/2295` (**93.81%**: code `93.07%`, edit `98.56%`, prose `89.80%`). Thus `6.19%` of target tokens (up to `10.20%` on prose) cannot be drafted by the 65536 shortlist alone. Full-vocab W4 (`low_options & 4`) eliminates this ceiling, but `heads1.log` measured a `+0.244 to +0.277 ms` 1-rank head penalty versus `screen64` (vs `+0.018 to +0.048 ms` for `W4short`). Recommend measuring paired live acceptance + end-to-end time on GPU before choosing `W4short` vs `W4full`.

## 7. Re-evaluate Zero-Cost Suffix Policy at C2/C4 Under Adaptive-K
- **Observation (offline CPU replay model, NOT a GPU claim):** In `public-mtp.jsonl` CPU replay, `suffix=true` lowered modeled mean decode ms at C1 (`8192`: `1226.45` vs `1245.64`; `1M`: `1524.54` vs `1571.04`), but **increased** modeled mean decode ms at C4 (`8192`: `1984.60` vs `1975.73`; `250K`: `1988.35` vs `1970.31`) and `8192 C2` (`1621.50` vs `1596.65`), because a suffix lane is excluded from `ready` and changes co-batched MTP drafting depth. Recommend A/B testing `suffix` separately at C2/C4 on GPU before assuming it always dominates.

## 8. `strictK7` Drops High Fraction of Drafted Rows at C1
- **Observation (offline CPU replay model, NOT a GPU claim):** Because `strictK7` enforces `floor(1) = 3` (`d < 3` unconditionally), `allocate()` later drops 35.7%–47.1% of drafted rows at C1 (e.g., `8192 baseline8k`: `497/1137 = 43.7%` dropped; `250K wide15`: `500/1062 = 47.1%` dropped), vs `14.9%–25.9%` for `earlyK7` and `12.3%–21.0%` for `legacyK3`. Prefer `earlyK7` over `strictK7` for live GPU A/B testing.

## 9. Multi-Rank GPU Verification Needed for W4 Heads
- **Observation:** `B/joint/heads1.log` tested only **1 rank** (`87392` full, `21856` short). Our CPU test verified all 3 ranks (`[0,87392,174784]` full, `[0,21856,43712]` short) end-to-end through `w4_pick`, `draft_cand_top2`, `read_screened`, and `draft_map`, but Rank 1/2 `base` offsets and `draft_map` mapping have not yet been exercised on hardware.
