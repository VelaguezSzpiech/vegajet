# Lane 3 — offline Fast adaptive MTP

**Staged, opt-in. No GPU result.** Keep legacy as control. Test the early-stop variant first for 256 visible tokens; the strict floor regresses short-context solo and is mixed overall. There is no public-trace evidence of a benefit from K6/7. No external drafter work.

## Integration

Overlay only `tools/m5n/{m5n_fast_policy.hpp,m5n_fast_planner.inc,m5n_wide_sched.hpp,m5n_lane_sched.hpp}` and `tests/{test_m5n_fast_policy.cpp,m5n_fast_k_replay.cpp,m5n_fast_k_calibrate.py}` at the same relative paths. The staged lane header includes the concurrent shared-prefix-view change observed in P. Check for newer upstream edits before copying. Do not copy `tmp/`. The read-only source tree was not modified.

`engine-suggestions.diff` is separate, not applied to P. It adds two benchmark-only flag bits in `m5n_fast_bench.inc` and prints `FAST_K` proposal counts in `vj_m5n_engine.cpp`. Applied to scratch copies and checked with host `g++ -fsyntax-only` using the B/host macro set plus `M5N_FAST_BENCH`; no link or execution. Reserve bits 1024 and 2048 or remap if another lane took them. Keep `core/m5n_spec.hpp`, generic CLI limits, scalar generation, kernels and MTP append unchanged. Rebuild all host users of the headers together.

* Unchanged `FastPolicy` defaults and old flag words: legacy, maximum 3. `FastPolicy{true,true,false,9,true}`: suffix first, adaptive, strict K. Add a final `true` for optional economic stopping below the nominal solo floor. Pass `max_k=7` to `run_lanes_wide` (the caller's cap is never raised); only Fast adaptive mode accepts >3. Set `fair` as in the paired control.
* Example on the observed `both` control 866: `variant compare both 2048 866` with `decode code 1 3 256 0`; compare `variant compare strictK 2048 1890` and `variant compare stopK 2048 3938`, each with `decode code 1 7 256 0`. Keep the same suite, fixture, index and raw greedy reference; repeat for prose/edit and widths 2/4. Use fresh raw controls and the existing paired/reverse checks, not replay IDs as live proposals. No change to reverse m=0. Without the index bits the corresponding flag words are 96, 1120, 3168.

## Invariants

K is neural proposal depth, **not** a forced number of physical verify rows. Live width, not reserved slots, sets C1 K3–7, C2 K1–3, C3/4 K1–2. EOS, remaining room and explicit caller cap take priority. DP can omit unprofitable rows. The existing private 12-token suffix has priority over both fresh MTP and carry. Fast-only margin priors, online counts and reach cover all seven depths; the global three-depth gate never receives a deeper index. `WideStats::mtp_proposed[0..7]` counts fresh neural budgets actually issued (0 includes direct tails); `continued` counts offers, not acceptances. Existing per-request histograms retain physical K0–5 semantics.

DP caps each run at six inputs. The sixth prediction is the bonus, not a seventh fed row. Only a strong solo streak with room for seven proposals can buy the sixth as a bridge (reach ≥.70, previous margin ≥6, launch estimate <.5 ms; heuristic guard). A weak sixth can stop there. Only six exact matches including the bonus and a still-live request permit a one-shot seventh candidate next round. Otherwise discard it. No speculative hidden pointer survives verification. A carry has `drafted=false` so append rebuilds **including row zero** from target hidden; fresh neural paths skip only their already-written first row. No extra MTP storage: engine draft window 128 vs 2048 ring, target convolution 8 slots with at most six fed per lane.

## CPU evidence

`bash check.sh` from this lane (P/B overridable) runs calibration, ASan+UBSan plus libstdc++ assertions, Fast and plain wide regression, plain lanes and trace replay. PASS: 1,152 private completions plus deterministic depth 3–7, bonus mismatch, EOS, short tails, continuation, append ownership, and ring checks. Also syntax-checked combined `M5N_SUFFIX` + Fast. Separate original vs staged legacy K1/2/3 replay (`tmp/parity.cpp`): 84,894 lines of draft/verify positions and summaries byte-identical, SHA256 `3d96773993556ae7979aafea803f7a32b4240403d0da1ec7ee2fc8e0398d2236`.

`tests/m5n_fast_k_calibrate.py` checked all nine `public-mtp.jsonl` traces against raw `.mtp` rows. Conditional means .654/.589/.543/.519/.460/.377/.372, excluding truncated labels. Reached counts 2295/1495/880/478/248/114/43. Bin priors use 16 pseudo-observations from the preceding fitted depth, monotone pooling and .995 ceiling. `suffix/calibration2.log` supplied the anchor seed and multi-lane curves; `idx2b.log` 8192 non-exact verify samples informed C1 warm prices (~5.94/8.38/9.37/10.04/10.84/11.49 ms). The latter log was partial, not a performance result for this change.

**In-sample CPU projection, mean decode ms per cohort, lower better.** First prefill token + 255 greedy transitions per chat. Three rotations of public code/edit/prose; C4 repeats one trace, C2 uses pairs. Full document and question IDs, actual draft IDs/margins and solo launch times, modeled batch launch and .105 ms append, context-specific baseline verify curves with interpolation (C3 approximated by group). No prefill, host lookup, device contention, or numerical divergence modeled. No C4 at 1M under the private arena. Outputs matched all replay tokens; no K6/7 in public replay. Details `tmp/projection.log` (modes 0/1/2).

|Context|C|Legacy K3|Strict|Early stop|
|---:|---:|---:|---:|---:|
|8192|1|1242.88|1275.19|1224.71|
|8192|2|1629.19|1631.95|1621.38|
|8192|4|2031.58|1995.05|1988.53|
|249984|1|1253.97|1271.91|1248.16|
|249984|2|1633.23|1644.91|1619.25|
|249984|4|2030.29|1997.70|1987.40|
|1047552|1|1572.70|1557.78|1524.13|
|1047552|2|2082.96|2084.62|2079.14|

Early-stop estimates are 0.18–3.09% below control, small enough to require paired hardware validation. No deployment, index or ledger changes.
