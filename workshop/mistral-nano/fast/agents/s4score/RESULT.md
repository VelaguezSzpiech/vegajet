# Offline Audit of `swarm4` Measurement Parser & Promotion Gates

**VERDICT: FAIL (block promotion until P1 items are fixed and re-verified)**
- **P0:** 0
- **P1:** 8
- **P2:** 9
- **Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU & local read-only files only. No builds, no GPU, no live edits.
- **Note on live run:** `B/swarm4/live.log` was incomplete at audit time (56 completed `S4_DONE` turns of 173, 58 `S4_ARM` headers, no `S4_COMPLETE`). Did not wait; audited code/plan/references and snapshot invariants only. No performance claims are made.

## Scope & Files Read (Read-Only)
- `B=/srv/dev-bulk/builds/m5n/fast`: `swarm4/{analyze.py,quality.py,score.py,replay.py,live.plan,monitor.py,plan.py,pre.py,job,warm,submit-wave,live.log,health.jsonl,health.jsonl.vr,pre.ras}`, `early-vrmem`, `ras-check`
- `P=/srv/dev/projects/m5n-fast`: `tools/m5n/{m5n_swarm_bench.inc,vj_m5n_engine.cpp,m5n_lane_sched.hpp,m5n_wide_sched.hpp,m5n_retained.inc,m5n_concise.hpp,m5n_concise.inc,m5n_heat.hpp,m5n_hsa.hpp,nano.py,teacher_gate.py}`
- `R=/srv/dev-bulk/builds/m5n/release`: `work/goal130/sparse7.log`, `work/goal130/sparse7/teacher{1,3}.f32`, `work/ten100.xSt4H2/{stock.f32,truth.i32}`
- Supporting runtime references: `$HOME/local-ai/staged/gpuq-thermal-policy/monitor.py`, `/srv/ai/work/nano-fast/swarm4/run1/{baseW1,q8W1,turbo0W1}.f32`

## Verification Artifacts Written (Under `s4score/` Only)
- [verify_bugs.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/tmp/verify_bugs.py) — offline synthetic/static verification of key defects (15/15 assertions passed)
- [verify.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/verify.log) — captured stdout of `verify_bugs.py`

## Confirmation Matrix

| Audit Area | Status | Evidence / Notes |
| --- | --- | --- |
| Metric & ID mapping | **PARTIAL (P1/P2)** | `S4_ARM`/`S4_DONE`/`VJ_M5N_RESULT` IDs match `live.plan` (first 58 `S4_ARM` match exactly); `[q['id']]==range(c)` and distinct `lane` enforced (`analyze.py:56-57`). `rounds+accepted==len(ids)-1` holds across 56 completed snapshot turns. `decode_ms` matches `ver+launch+append` within `<=0.1 ms` on snapshot turns. **However:** `ANSWER` `first`/`full` start at `cohort_start` before prefill (`vj_m5n_engine.cpp:4424`) and leave `first=0.0` when thoughts never close (28 `native` rows in snapshot); `native` speed gate uses `device` (`decode_ms`, excluding host/suffix overhead) while `direct` uses `wall` (`vtps`). |
| Cached slot | **PASS (with P2 gap)** | Engine allocates `lanes+1` `cache_slot` (`vj_m5n_engine.cpp:5108`) and `lanes+1` `mtp_cache` (`vj_m5n_engine.cpp:1288`); `restore()` checks `common.tokens.size()==prefix` and `shares_common(resident[l])` (`m5n_swarm_bench.inc:31-33`). `analyze.py:41` flags `cached_tokens!=t['prefix']` and line 174 blocks eligibility. **Gap:** `prompt_tokens` exact length vs input file and `score.py` `runs[1]` `cached_tokens`/`ids`/`prompt_tokens` are not checked. |
| Scale | **PASS (with P1 concise gap)** | `m5n_swarm_bench.inc:129` rejects non-finite or out-of-`[0,1]` scale; `restore()` calls `thoughts.start(l,0,0)` (`m5n_swarm_bench.inc:41`); `prefill_lane` calls `thoughts.start(lane,prompt,concise)` only when `first>=0` (`vj_m5n_engine.cpp:4482`) and resets on completion (`vj_m5n_engine.cpp:4660`). **Gap:** `m5n_swarm_bench.inc` does not assert `scale==0` on `direct`/`native`, and `concise` evaluation drops capped/empty pairs without gating. |
| Raw parity | **FAIL (P1)** | `control()` omits `k` (`analyze.py:14`), `paircmp` compares full `ids` with `strict=True` (`analyze.py:95-104`). **Defects:** `max` lacks `k=0` for `recall` at `C8`, `answer` at `scale=0`, and `native` (`live.plan:71-72,105,140,200,252`; `analyze.py:163-164`); `q8`/`turbo` only have `k=0` for `direct prose 10` at 250K/8K (no `code`, `edit`, `C8`, `recall`, `answer`, or `native`). `ok['parity']` does not verify which turns were covered (`analyze.py:155`). |
| Teacher references | **PASS (with P1/P2 gaps)** | Thresholds match required values (`analyze.py:145`): `base`/`q8` `>=638, KL<=0.001`; `turbo0`/`turbo` `>=634, KL<=0.003`; `max` `KL<=0.012` (no top-1 floor). Read-only CPU check confirmed `sparse7/teacher1` == `run1/baseW1` == `run1/q8W1` (`638`, `KL=0.000800194`, `peak=0.027709389`, `max_abs=5.09709549`) and `sparse7/teacher3` == `run1/turbo0W1` (`634`, `KL=0.001746869`, `peak=0.056986342`, `max_abs=6.29409862`). **Gaps:** `ok['teacher']`/`ok['widths']` do not assert `widths` keys `== {20, 30}` (`analyze.py:148,154`); `teacher_gate.py:37` does not enforce `len(truth)==640`; `quality.py:33` omits `allow_nan=False`. |
| Per-C8/C10 256 visible distinct from native historical | **FAIL (P1)** | `direct` uses `prose`/`code`/`edit` ending in `[/INST][THINK][/THINK]...` with `all256 = all(visible==256 and tokens==256)` (`analyze.py:61`), distinct from `native` (which emits `[THINK]` and stops with `h>0, v<256`). **Defects:** (1) `base` and `turbo0` skip `ok['visible']` (`analyze.py:150-156`), (2) `perf()` hardcodes `249984` and never gates `8160` speed (`analyze.py:169`), (3) `live.plan` omits `turbo0` at `8160` so `turbo`/`max` have no matching 8K golden control, (4) `direct` speed only checks harmonic mean across `prose/code/edit`, not per case, (5) `native` does not assert `tokens==256`. |
| Thermal | **PARTIAL (P1/P2)** | `monitor.py` starts `early-vrmem` (`<=118`), checks `ras()`, `VmSwap==0`, `telemetry(175)`, `vram<=30.2`, logs `vr` and temps every 0.5s. `HeatGuard` soft-pauses at `v>=122 || j>=88 || m>=71` (`m5n_heat.hpp:113`). **Defect:** `analyze.py:89` accepts `data['vr']<126` (above the `122` soft-pause threshold), does not gate `cool_ms`, misses any pause during `shorten()` (`m5n_swarm_bench.inc:116`), and does not verify `health.jsonl` coverage/gaps or `pre.ras`/`post.ras` ordering/timestamps. |
| Admission | **PARTIAL (P2)** | `monitor.py:8-9` enforces `gpuq verify` `cards==[0,1,2]`, `power_cap==175`, `mclk_mhz==1140`. `submit-wave` runs `pre.sha256`, `protect`, `SHA256SUMS`, `gpuq explain`, `ras-check`, `early-vrmem`, and checks `post.queue`/`post.ras`. **Gaps:** `analyze.py` does not check `pre.queue`/`post.queue`, `monitor.py` exit status, or `server.out` grant line; `score.py:29-31` auto-submits a GPU job (`bash submit-wave`) if `live.log` is absent. |

## Detailed Findings & Actionable Changes

### P0
None found in the static/offline audit.

### P1 (Mandatory Before Any Promotion)

1. **`concise` gate silently drops capped/empty pairs and pools all contexts/widths**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L123-L135), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L157-L161)
   - **Issue:** Pairs where either `scale=0` or `scale=0.85` hits `ended!='eos'` or has blank `visible` text are moved to `caps` and excluded from `ok['concise']`; `caps` is never gated in `eligible`. Moreover, `g` pools all `(prefix, c)` buckets together. Verified in `verify_bugs.py`: 35/36 dropped/regressed pairs + 1 improving pair still returns `ok['concise'] = True`.
   - **Fix:** Gate `caps` explicitly (no `eos -> length` regressions or cap rate limit, e.g., `len(caps)==0` or explicit regression check), require valid pairs in every `(prefix, c)` bucket (`{249984, 8160} x {8, 10}`), evaluate `hidden`, `effective`, `full` (and optionally `first`/visible completeness) per bucket, and fail closed if any bucket is empty.

2. **No 8K (`8160`) speed gate, and `turbo0` is missing at `8160`**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L165-L173), [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan#L155-L253), [plan.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/plan.py#L82)
   - **Issue:** `perf()` hardcodes `coverage[key,249984,c,n]['vtps']`, ignoring all `8160` short-context turns. `plan.py:82` skips `turbo0` when `prefix==8160`, so `turbo` and `max` lack a matching golden control at 8K.
   - **Fix:** Include `turbo0` for all `direct` cases at `8160` in `plan.py`/`live.plan`, and extend `perf()` / `ok['speed_C8']` / `ok['speed_C10']` to require candidate faster than matching golden at **both** `249984` and `8160` (and check whether per-case `prose`/`code`/`edit` beats golden rather than harmonic mean alone).

3. **Incomplete raw (`k=0`) parity coverage for `max`, `q8`, and `turbo`**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L155), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L162-L164), [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan#L71-L72), [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan#L105), [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan#L112-L118), [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan#L140), [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan#L200), [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan#L207-L212), [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan#L252)
   - **Issue:** `max` lacks `k=0` raw parity for `recall facts` at `C8` (only `C10` checked), `answer think_mix` at `scale=0` (only `scale=0.85` checked), and `native` (`C8`/`C10`). `q8` and `turbo` only check `k=0` on `direct prose 10` (2 turns total; no `code`, `edit`, `C8`, `recall`, `answer`, or `native`). `ok['parity']` only checks `checked[a] > 0 and replay[a] == checked[a]`, without verifying which turns were checked.
   - **Fix:** Add missing `k=0` turns to `live.plan` (at minimum `max` `recall C8` and `answer scale=0`, plus representative `C8`/`code`/`edit` for `q8`/`turbo` as required by policy) and explicitly assert the exact set of checked parity keys in `analyze.py`.

4. **Golden controls (`base`, `turbo0`) skip `ok['visible']`, and candidates do not depend on control eligibility**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L150-L156), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L171-L174)
   - **Issue:** `base` and `turbo0` only check `hardware`, `teacher`, and `golden` reproduction; they skip `ok['visible']` (all 256 visible tokens on `direct`). If a control emits `[THINK]` or stops early on `direct`, it stays `eligible=True` and distorts `vtps` comparisons. In addition, `decisions['q8']` never checks `decisions['base']['eligible']`, and `decisions['turbo']`/`decisions['max']` never check `decisions['turbo0']['eligible']`.
   - **Fix:** Move `ok['visible']` (and expected `coverage` key completeness) outside the `else:` branch for all arms, and require `control_eligible` (`base` for `q8`, `turbo0` for `turbo`/`max`) inside `decisions[a]['eligible']`.

5. **`ok['teacher']` and `ok['widths']` silently pass when `widths` is empty or incomplete**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L148), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L154), [quality.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/quality.py#L26-L31)
   - **Issue:** `all(... for k in z.get('widths', {}).values())` and `all(k[0] for k in z['widths'].values())` evaluate to `True` on `{}` or if only one width is present.
   - **Fix:** Assert `set(z.get('widths', {}).keys()) == {20, 30}` for `q8`, `turbo`, and `max` (and verify `teacher_gate.py:37` asserts `len(truth) == 640`).

6. **Unprotected `ZeroDivisionError` in harmonic-mean speed calculation**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L47), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L170)
   - **Issue:** If any `direct` turn emits `0` visible tokens (e.g., stuck in `[THINK]`), `vtps == 0.0`, and `3/sum(1/i for i in y)` crashes `analyze.py` instead of emitting `promotion.json` with `eligible=False`.
   - **Fix:** Return `0.0` (or `None` and `speed_C*=False`) when `any(i <= 0 for i in y)`.

7. **`VrMem1` pass ceiling in `analyze.py` (`<126`) exceeds `HeatGuard` soft-pause threshold (`>=122`)**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L89), [m5n_heat.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_heat.hpp#L113), [early-vrmem](file:///srv/dev-bulk/builds/m5n/fast/early-vrmem#L6)
   - **Issue:** `analyze.py` accepts `vr` values `122..125`, which exceed the engine's soft-pause limit (`122`) and rely on 0.5s polling (vs `HeatGuard`'s 0.1s polling). Also `cool_ms` is recorded but never bounded.
   - **Fix:** Align `analyze.py` with the intended ceiling (e.g., `vr < 122` for unpaused clean runs, or explicitly report/gate `122..125` excursions and cross-check `thermal pause_ms=` from `live.log`).

8. **`score.py` discards `runs[1]` metadata validation and auto-submits GPU work if `live.log` is missing**
   - **Refs:** [score.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/score.py#L29-L32), [score.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/score.py#L38-L43)
   - **Issue:** `merged` copies `runs[0]` and only averages `decode_ms` from `runs[1]`, so `result()` validates `cached_tokens`, `len(ids)`, `id` set, and `prompt_tokens` for `runs[0]` only — corrupt metadata in `runs[1]` goes unchecked. Line 32 checks substring `'S4_COMPLETE '` rather than `'S4_COMPLETE 79 173'`. Lines 29-31 run `bash submit-wave` if `live.log` is absent, making accidental offline invocation unsafe.
   - **Fix:** Call `result()` assertions on both `runs[0]` and `runs[1]` separately (asserting matching `id`, `prompt_tokens`, `cached_tokens`, `len(ids)==256`, `ended=='length'`), match exact `S4_COMPLETE 79 173`, and require an explicit flag (e.g. `--submit`) before invoking `submit-wave`.

### P2 (Defense-in-Depth & Reporting Accuracy)

1. **`native` speed gate uses `decode_ms` (`device`), hiding host/suffix overhead** (`analyze.py:167`, `score.py:14`, `vj_m5n_engine.cpp:4541,4576,4602,4657`): Snapshot `live.log` shows `host` overhead of ~`32-34 ms` on `q8`/`turbo` vs ~`12-20 ms` on `base`/`turbo0` due to host-side work excluded from `decode_ms`. Pair/report `wall`-based `tps` alongside `device` so host regressions cannot be hidden.
2. **`ANSWER` `first`/`full` include all `c` lane prefills and emit `0.0` when unfinished** (`vj_m5n_engine.cpp:4424-4430`, `analyze.py:39,59`): `cohort_start` runs before prefill; `first==0.0` passes `0<=first<=full` and skews `med(first)` on `native`. Gate/report unfinished rows separately and distinguish prefill-inclusive `full` from decode `wall`.
3. **`host` metric mixes in `stay_cool()` pauses during decode** (`analyze.py:45`, `vj_m5n_engine.cpp:4532,4568-4572`): `stay_cool()` sits outside `ver`/`launch`/`append` but inside `wall` `ms`. Also `shorten()` (`m5n_swarm_bench.inc:116`) runs outside any `S4_ARM`/`S4_DONE` pause delta.
4. **Weak `recall` check** (`analyze.py:49,153`): Case-insensitive substring match for `('conductor','70dc','74dc')` ignores word boundaries, contradictions, and `ended=='eos'`. `base`/`turbo0` do not run `recall` in `live.plan`.
5. **Weak `replay.py` validation & mixed summary stats** (`replay.py:12,23-25`): `raw.get(key(t))==order(t)` silently turns missing `k=0` controls into `exact=False` without distinguishing missing vs mismatched; omits `cached_tokens`, `prompt_tokens`, `health.json['ok']`, and `thermal_pause_s==0` checks; pairs median `vtps` with max `wall_s`; skips `recall`, `answer`, and `native` turns.
6. **Weak `health()` regex and missing coverage checks** (`analyze.py:81-90`): `re.findall("'ue': 0", ...)` / `"'de': 0"` are hardcoded to `18`/`3` substring matches rather than structured parsing; does not verify `post.ras` timestamp > `pre.ras`, `ce` counts, `health.jsonl` non-empty/gap/duration coverage, `j/m/vr > 0`, `pre.queue`/`post.queue`, or `int(blocks)>0` on `release`.
7. **Missing `prompt_tokens`, `spec`, `lanes`, `chunk`, `ids<=max_new`, and `native tokens==256` checks** (`analyze.py:38-41,58-61`): `analyze.py` does not assert `row['prompt_tokens']` matches expected input length, `len(ids)<=t['n']`, `row['spec']==('mtp' if t['k'] else 'off')`, or `all(tokens==256)` on `native`.
8. **`teacher_gate.py` / `quality.py` strictness** (`teacher_gate.py:37`, `quality.py:8,33`): `teacher_gate.compare()` does not assert `len(truth)==640`; `quality.py` hardcodes `out` path and writes `quality.json` without `allow_nan=False`.
9. **`monitor.py` termination & telemetry logging** (`monitor.py:38,51-52`): `p.terminate(); p.wait()` has no timeout/`SIGKILL` fallback; `power1_cap` and `mclk` are asserted live but not persisted in `health.jsonl`. Also `m5n_swarm_bench.inc` does not assert `scale==0` on `direct`/`native`.

## Verification Summary
1. `VJ_ALLOW_GPU=0 python3 -IB /srv/dev-bulk/builds/m5n/fast/agents/s4score/tmp/verify_bugs.py` → `ALL_CHECKS_PASSED` (15/15; saved to [verify.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/verify.log)).
2. Read-only `teacher_gate.compare()` check on `sparse7/teacher{1,3}.f32` and existing `run1/{baseW1,q8W1,turbo0W1}.f32` confirmed exact match against `stock.f32` + `truth.i32` (`638 / 0.000800194` lossless, `634 / 0.001746869` Turbo).
3. Read-only `live.log` snapshot check (56 completed turns, 58 `S4_ARM` headers): exact match to `live.plan[:58]`, `0` cache/round/`decode_ms`-vs-sum mismatches, `28` `native` rows with `first=0.0` (unfinished thoughts).
4. Python `ast.parse` syntax check passed on `analyze.py`, `quality.py`, `score.py`, `replay.py`, and `monitor.py`.
