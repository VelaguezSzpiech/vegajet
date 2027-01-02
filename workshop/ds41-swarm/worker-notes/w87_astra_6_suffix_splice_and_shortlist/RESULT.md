# W87 Astra #6 — Lossless Acceptance Booster: Hybrid Suffix+Neural Splice, Adaptive `min_match`, and DSpark Shortlist/Confidence Audit

Lane workdir: `/srv/dev-bulk/vj-ds41-swarm/w87_astra_6_suffix_splice_and_shortlist`
Reference repo: `/srv/dev-bulk/vj-ds41-swarm/repo` @ `57fc767` (untouched)
Deliverable patch: `lane.patch` (`git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check lane.patch` → OK)
Isolated build: `work/repo` + `work/build` (`-DVEGAJET_CPU_ONLY=ON`, Release, Ninja, `nice -n 15 -j2`)

## 1. What was implemented

All new behavior is **opt-in**, default **off**: `VJ_DS41_SPEC_SPLICE=1` (also parsed by
`spec_cascade::config_from_env`, exposed as `CascadeConfig::splice`). With the flag unset, the legacy
`min_match=4`, legacy extension gate, and legacy `max_draft`/`M<=6` neural cap are unchanged.

Files changed (see `lane.patch`):

- `core/spec_cascade.hpp` / `core/spec_cascade.cpp`
  - `kSpliceEnv = "VJ_DS41_SPEC_SPLICE"`, splice/adaptive config fields, stats, `SuffixDraft`/`SuffixExtension`
    diagnostics (`adaptive_short`, `effective_min_match`, `recent_end`).
  - Recency-weighted adaptive short-match gate over the last 256 committed tokens.
  - `ZeroTaxCascade::splice_after_neural(draft, max_total_drafts)` — suffix-after-neural tail splice.
  - `ZeroTaxCascade::effective_max_draft()` — in splice mode widens the suffix budget to `max_burst_rows-1`
    (capped at 11 for M=12), so a wide arena is not throttled at 5.
  - Short-context (order `< N`) follower counts maintained only in splice mode so adaptive 2/3-token matches
    get real confidence/support evidence instead of failing on an unseen order-4 context.
- `core/vm_engine.cpp`
  - Splice-enabled neural path uses `splice_after_neural` up to `verify_max - 1` (5 at M=6, 11 at M=12) on both
    the DSpark and MTP branches; legacy path unchanged when the flag is off.
  - When splice is on and the runtime/verify plan arms M=12, the wide `max_burst_rows`/`single_pass_rows`
    budget is armed before the cascade is constructed (even if only the plan, not an env var, supplied M=12).
- `tests/test_spec_cascade.cpp` — new adaptive-min-match, backoff/re-arm, recency, EMA, splice API, M=6/M=12
  cap, and lossless greedy simulation tests (2,708 checks total).
- `tests/test_spec_replay.cpp` — corrected stale zero-flag expectations to the repo's certified M=6 default and
  added an explicit M=12 repeat run plus `VJ_DS41_SPEC_SPLICE` env propagation check.

## 2. Algorithm design

### 2.1 Adaptive `min_match` (`splice=true`)

A suffix match shorter than `cfg.min_match` (default 4, down to `adaptive_min_match=2`) is admitted only when
**all** hold:

1. **Recency-weighted occurrence in the last 256 tokens**: scan backwards over committed history for occurrences
   of the current suffix (or of the suffix of `history + neural_tail` for extension) whose start is within the
   last `short_match_window=256` tokens. The **most recent** occurrence is used for continuation (`recent_end`),
   not the suffix automaton's oldest `first_end`; `recent_end` is exposed for tests.
2. **Unique / very recent**:
   - length 2: exactly `1` occurrence in the 256-token window (strict uniqueness);
   - length ≥ 3 (and `< min_match`): `1` occurrence **or** newest occurrence ≤ 64 tokens back (so repeated
     code/prose phrases still qualify).
3. **Healthy acceptance EMA**: rolling draft-acceptance EMA (seed 0.70, `0.75*ema + 0.25*accepted/proposed` on
   each `observe_cycle`) must be `>= adaptive_min_ema = 0.50`.
4. **Immediate miss backoff**: a cycle that used an adaptive short match (suffix-only or splice extension) and
   accepted no adaptive token (`accepted <= short_prefix`, where prefix is the neural prefix length for a
   splice and 0 for suffix-only) immediately sets `short_backoff_=true` → floor returns to configured
   `min_match` (4). The gate re-arms after `short_match_rearm=4` consecutive accepted cycles.

Length-2/3 matches also evaluate confidence against the short context order (`min(support_order, match_length)`)
in splice mode, avoiding false zero confidence when the preceding order-4 context is novel.

### 2.2 Suffix-after-neural splice (zero extra GPU cost)

After the neural drafter (DSpark, 1..5 tokens; MTP path too) proposes `K_d` tokens:

```
cascade.splice_after_neural(dd, cap)   // cap = min(room, verify_max_drafts, effective_max_draft)
```

- Queries the suffix automaton on the predicted tail `history + dd`, appends suffix continuations up to
  `verify_max - 1` total drafts (5 at M=6, 11 at M=12).
- Existing `splice_weak_tail` and legacy `extension_after` (when `splice=false`) stay untouched.
- On a long confident repeat/code suffix (`match_length >= 8`), splice mode also lets a stale
  `AdaptiveSuffixGovernor` prose backoff be overridden for that cycle so a turning-easy repeat stream is not
  throttled for the rest of the cool-down; normal prose backoff/probe behavior is unchanged.
- **Lossless by construction**: verification is unchanged greedy prefix verification; longer/shorter draft
  batches commit the same greedy token prefix. Every new simulation and replay test asserts exact target-stream
  equality.

## 3. DSpark shortlist audit (`core/dspark_shortlist.{hpp,cpp}` + `ds41_fr_spec_32k.bin`)

### Findings

- **Format/validation is strong**: `load()` validates sorted unique ids, inverse map round-trip, exact section
  sizes, and balanced per-rank row counts. The text FR-Spec table path is accepted directly, and the delivered
  DS41 table (`vocab=129280`, 32,768 rows, sha256 `25666...6d656`) passes parser/balance checks and includes
  EOS/control/pinned IDs (`0..258` byte IDs and `128000..129279` added tokens, 0 missing; `eos=1` present).
- **32K static coverage (measured in the table report)**: token-weighted held-out coverage is high —
  97.99% English docs, 98.13% English agent, 99.18% C++, 98.56% Python, 99.61% calib held-out — while unique-id
  coverage is much lower: **66.8%** English prose, 69.2% docs, 85.2–86.0% code. Thus rare identifiers/prose
  content words are off-list; the full-vocab verifier keeps output lossless, but off-list truth tokens become
  draft misses.
- **No prompt/domain adaptation in the DSpark shortlist path**: `dspark::Shortlist` is a static 32K file.
  `core/fr_spec.{hpp,cpp}` already has `ShortlistManager`/`AlwaysInclude::prefer` (prompt + recent-context
  injection, 25% prefer budget, rebuild at >2% window miss rate, min 2048 verified tokens), but the DSpark
  shortlist loader does not use it. `load_text_table()` also hard-caps to `kShortlistRows=32768` even if a table
  has more rows; there is no DSpark-side row-count override.
- **Row balance vs frequency mass**: row counts are balanced `10944/10944/10880`, but because the loader sorts
  selected IDs ascending and shards contiguous ID ranges, the delivered table's frequency mass is concentrated
  on rank 0: **90.7% rank 0 / 6.3% rank 1 / 2.9% rank 2** (rank 0 owns IDs `0..43103`, including the `0..258`
  controls whose table mass is 25.2%). This is **not a correctness bias** (all ranks compute equal rows and the
  merge is exact/global), but it matters if rank-pruned drafts or winner-based early-exit are ever added.
- **Vocabulary binding**: `dspark::load()` validates ids against the table's own `vocab` only; `vm_engine`
  subsequently checks `output.weight` per-rank rows equal `draft_shortlist.vocab` and fails setup on mismatch
  (auto-discovered bad tables are ignored with a warning, falling back to full vocab losslessly). Still, a
  custom table without `# vocab` derives its bound from max id and relies on that later check.

### Exact recommendations

1. **Keep the delivered 32K FR-Spec table as the default** for DS41; it already covers 98–99% of token mass on
   English/code/brief and is strictly lossless with full-vocab verification. Do not blindly switch to 64K: for
   prose the remaining ~33% unique IDs are mostly rare and 2× draft-head rows doubles head work for diminishing
   token-mass return.
2. **Prefer prompt/context injection over wider tables for rare tokens**: add/route a `prefer` set of prompt and
   recent-window tokens (e.g. last 4096 context tokens, capped at 25% of rows) and always include
   EOS/stop/tool/control tokens (`must`) when building/rebuilding the DSpark shortlist. Wiring a periodic
   rebuild (`ShortlistManager`: miss-rate > 2%, ≥ 2048 verified tokens, `prefer_window=4096`) would recover
   repeated code identifiers and prose names missed by the static 32K table.
3. **Expose a DSpark row-count override (or document the 32K cap)**: if a 64K table is built, allow
   `load_text_table()` to take it instead of silently truncating to 32K; gate 64K use on measured
   `shortlist_miss > 2%` for prose/code.
4. **Keep current equal-row striping**, but do not add winner-based rank early-exit without first balancing
   frequency mass across ranks (or stripe by frequency round-robin). If offline table parsing ever accepts
   ranked-only unsorted files, sort by count when counts are present (counts mode already sorts); require
   `# vocab` for production tables.

## 4. `VEGAJET_DSPARK_P_MIN=0.20` / `K_min=2` / `K_max=5` audit

`p_i = sigmoid(conf_logit_i)`, cumulative `S_i = prod_{j<=i} p_j`, stop at first slot `i` with `S_i < p_min`,
return `max(min_keep, i)`. With defaults `p_min=0.20, min_keep=2, max_keep=5`:

- **`K_min=2` dominates the threshold below 2 slots.** A failure at `i=0` returns `max(2,0)=2` (forcing slot 1
  unseen/unchecked); a failure at `i=1` returns `2` and keeps the failing slot. The p_min threshold is only
  effective for `K>2`.
- **Cumulative survival is not a throughput-optimal rule.** Using the calibrated verify cost table
  (`raw M=1=9.37 ms`, ver M=3..6 = 19.8/21.6/24.3/25.4 ms, DSpark 2.7 ms; `E_tot(k)=1+Σ accepted`):

| Trace (probs) | Optimal k | Optimal tok/s | k kept by p_min=.20,Kmin=2 | tok/s @ kept k | Delta |
|---|---:|---:|---:|---:|---:|
| P_CODE-like E~3.57 `[.93,.91,.89,.86,.72]` | 5 | 165.3 | 5 | 165.3 | 0% (good) |
| P_RAW-like E~1 `[.65,.50,.35,.20,.10]` | 0 (raw M=1) | 106.7 | 2 | 87.8 | **-17.7%** |
| mid prose `[.80,.65,.50,.35,.25]` | 0 (raw M=1) | 106.7 | 3 | 106.2 | -0.5% |
| low-conf prose `[.15,.10,.80,.80,.80]` | 0 (raw M=1) | 106.7 | 2 | 51.8 | **-51.5%** |

- **p_min sweep (K_min=2)**: lowering below 0.20 does not help prose (floor is 2 and low-conf prose still
  returns 2); raising to 0.30/0.40 cuts mid-prose to K=2 (103.1 tok/s) while keeping code K=5; at 0.50 code
  drops to K=4 (154.7 tok/s, -6.4%). With **K_min=1**, p_min=.30–.40 gives: P_RAW K=1 (95.5 tok/s vs 87.8),
  low-conf prose K=1 (66.5 vs 51.8), mid-prose K=2 (103.1), P_CODE K=5 (165.3) — better, but still cannot
  choose `k=0` because DSpark is already launched and K_min≥1 only trims the verify batch.

### Exact recommendations

1. **Preferred**: certify and enable the existing cost-aware depth governor (`VJ_DS41_DEPTH_GOV=1`, including
   its `k=0` raw M=1 fallback that skips the DSpark launch) — it chooses k=5 on P_CODE (165.3 tok/s) and k=0 on
   P_RAW (106.7 tok/s, **+21.5%** over the current p_min=.20/K_min=2 choice on that trace). When depth_gov is
   active the engine already bypasses the cumulative p_min cut.
2. **If keeping the confidence-only path**, change defaults to `VJ_DS41_DSPARK_K_MIN=1` and
   `VEGAJET_DSPARK_P_MIN≈0.35–0.40` (do not exceed ~0.45 or P_CODE starts truncating). This stops forcing two
   drafts on low-confidence prose while preserving full K=5 on code; it does not recover the raw-k=0 route.
3. Document/keep `K_min` floor semantics explicitly (`p_min` cannot cut below `min_keep`, so failures below the
   floor are intentionally overridden). Keep `K_max=5` for M<=6 DSpark neural blocks; M=12 is served by the
   suffix/splice wide arena, not by DSpark block_size expansion.

## 5. Simulated lossless `E` and `tok/s` uplift

CPU-only greedy simulation (`test_spec_cascade.cpp`): mock neural drafter proposes up to 3 tokens (72% correct
per token); suffix drafts/splices follow each config; every cycle verifies greedily and commits exact target
prefixes. Cost model uses the calibrated verify seeds above, no draft cost for suffix-only cycles, 2.7 ms DSpark
cost for neural cycles. Baseline is legacy `splice=false` (`max_draft=5`, legacy extension `min_match=4`,
neural room 5); splice runs the same config with `splice=true` (`VJ_DS41_SPEC_SPLICE=1` semantics; M=12 uses
effective draft budget 11). `E` below is accepted draft tokens per cycle; output is **bit-identical** to target
in every run.

| Trace | M | Baseline E | Splice E | Baseline tok/s | Splice tok/s | maxK | splices / adaptive steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 6 | 1.744 | **1.762** | 110.4 | **111.0** | 5 | 214 / 24 |
| Code | 6 | 1.954 | **2.152** | 119.3 | **126.9** | 5 | 182 / 34 |
| Prose | 12 | 1.744 | **2.178** | 110.4 | **119.3** | 11 | 204 / 19 |
| Code | 12 | 1.954 | **2.500** | 119.3 | **126.4** | 11 | 174 / 9 |
| Repeat | 12 | 4.999 | **10.985** | 236.2 | **374.5** | 11 | 0 / 0 (pure suffix bursting to K=11) |

Interpretation: M=6 gains come from adaptive 2/3-token short matches plus adaptive suffix-after-neural
extension; M=12 widens neural+suffix batches up to 11 drafts on prose/code, and removes the `max_draft=5` cap
that throttled repeat bursts (E +119.7%, tok/s +58.6%). All five runs assert exact greedy target equality.

## 6. CPU test results

Build (isolated copy, no `/dev/kfd`, no `gpuq`, no repo edits):

```bash
git -C /srv/dev-bulk/vj-ds41-swarm/repo archive HEAD | tar -x -C work/repo
cmake -S work/repo -B work/build -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
nice -n 15 cmake --build work/build --target test_spec_cascade test_spec_replay -j2
```

Results (`work/final_test_spec_cascade.log`, `work/final_test_spec_replay.log`):

- `test_spec_cascade`: **PASS — all 2708 checks passed**.
  - Existing brute-force degree/confidence, decision gate, env toggles, DSpark confidence dyn-depth, EVICT
    union/dedup brute force, legacy lossless loops all pass unchanged.
  - New tests verify: legacy `min_match=4` rejects 2-token match vs splice admits unique recent match;
    immediate short-miss backoff (`short_match_backoffs`), 4-cycle re-arm, EMA floor low disables adaptive,
    non-unique 2-token rejected, 3-token recent accepted, recency picks recent continuation (14 over 13);
    suffix-after-neural extends `{11,12}` to 5 drafts at M=6 and 11 drafts at M=12; burst `K=11`/rows=12 on
    repeat; adaptive-extension miss backoff.
  - Lossless simulations print the table in §5 and assert `out == target` for both baseline and splice.
  - 16K-history CPU latency (baseline default): code mean 1.10 µs / p99 3.46 µs, prose 0.76 / 2.74 µs, math
    1.03 / 1.97 µs, random 0.43 / 0.86 µs per commit+decide (well under 100 µs).
- `test_spec_replay`: **PASS**.
  - All existing replay fixtures pass; P_REPEAT M=12: `max_draft=11`, 56 suffix steps (56 with K>=10),
    neural=0, output == greedy M=1; zero-flag default verified as M=6 and explicit M=12 verified for wide suffix;
    `VJ_DS41_SPEC_SPLICE=1` env propagation checked (`cs.splice == true`, `max_draft=11`, wide burst rows).

Note: `test_spec_replay.cpp` in the reference HEAD had stale zero-flag assertions (expected M=12 and
`VJ_DS41_DEPTH_GOV=1` while HEAD `ds41_defaults.hpp` sets M=6 and depth_gov=0); the lane updates those
assertions to the actual certified M=6 defaults and keeps an explicit M=12 P_REPEAT coverage so the wide-arena
behavior remains tested.

## 7. Patch verification

```
$ git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check \
    /srv/dev-bulk/vj-ds41-swarm/w87_astra_6_suffix_splice_and_shortlist/lane.patch
# exit 0 (clean apply)
```

`lane.patch` contains only `core/spec_cascade.{hpp,cpp}`, `core/vm_engine.cpp`,
`tests/test_spec_cascade.cpp`, and `tests/test_spec_replay.cpp`.
