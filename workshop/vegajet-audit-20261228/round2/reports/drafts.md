## 1. Is the bottleneck real today?

**Drafting itself is not the bottleneck — it pays.** Installed build `bab54646` (`/srv/dev/opt/vegajet-hy41/current/COMMIT`, installed 2026-12-27 18:15), MEASURED one run each, ctx 1,048,576 (`hy41-flash/HANDOFF.md:5-14`): 8K raw 114.7 → drafted 162.7 tok/s; 64K 98.4 → 142.8; 200K 137.1; 980K 111.5.

**What caps it is the price of each extra verify row**, i.e. exactly the expert-set growth. MEASURED, same build, 8K, 7,702-token case, median µs per pass (A/B/A from `spd/work/cards/Q-*.log`, tabulated in `sprint-1227b/spb/work/RESULTS.md:15-23`): 1 row 9,752 → 2 rows 12,727 → 3 rows 15,825 → 4 rows 18,637. Marginal row 2,975/3,098/2,812 µs = 29-32 % of a raw step. Short-context equivalent (build `1e9e7784`, 12-26, `HANDOFF.md:139`): 6,917/9,033/10,649/11,917, marginal 2,116/1,616/1,268 µs. A marginal row at short context ≈ one full expert pass (gate/up 805 + down 545 µs, `HANDOFF.md:126-127`), so consecutive draft rows share almost no experts — DERIVED from the two tables.

**How the depth is chosen today.** `tools/hy41_engine_rows.inc:456,462`: `limit = spec_conf` applied to the **product** of the drafter's own confidences, `k = min(A.k, rows_for(q.conf, n, limit))`; live server passes `--spec-conf 0.80` (`current/hy41_serve.py:33`), arm `@k4` (`current/arm.txt`) → up to 3 drafts. A measured cost model, `draft::choose_len(conf, max_len, StepCost{base,row,draft})`, exists in `core/hy41_draft.hpp:120-133` and **is never called**.

**Claim "right 40 % when it says 70-80 %": partly confirmed.** I found no stored bucket table (`hy41_dfly_accept.py:report` prints one; no log kept). What exists is worse at slot 3: `draft/work/accept-zero.log:11-14` (CPU exact, tool text, 30 anchors, 12-25) states 0.9583 / 0.9067 confidence while measured reach is 0.50 / 0.133; `draft/work/NOTES.md:286` (294 anchors) gives conditional match [0.745, 0.517, 0.316] en, [0.823, 0.622, 0.503] code. MEASURED (cards, `HANDOFF.md:139`) accepted of offered: code 1.46/1.72, en 1.23/1.80, de 0.81/1.13, tool 1.61/2.26.

**"1M novel acceptance 1.27 tokens a step": DERIVED, mislabelled.** `ds41-iq1m/SCOREBOARD.md:11`, build `dec3b`, 26 Dec 13:42; it is emitted tokens/step *including the bonus* (`core/offload/ram_draft_loop.hpp:741-744`). Real accepted drafts ≈ 0.27. Recomputed from `mri/full1m/parts.csv` (150 steps, widths 94/37/16/3) it is **1.351**, not 1.27, and 63 % of steps verify no draft at all.

## 2. Fixes

**F1 — choose draft depth from measured step times, not from inflated confidence.** Change `hy41_engine_rows.inc:456-462` to call `draft::choose_len` with the loop's own `t_pass`/`t_draft` medians as `StepCost`, i.e. conf replaced by the measured per-slot conditional acceptance. Arithmetic (8K, `bab54646`, pass costs above, draft 1.44 ms): en joints .745/.385/.122 → L=1 1.745/14.17 = **123**, L=2 2.13/17.27 = **123**, L=3 2.25/20.08 = **112** tok/s; code joints .823/.512/.257 → 129/135/129. Max **+10 %** (prose), realistic **+3-5 %** on drafted decode, 0 on raw — discounted because the CPU acceptance is 12-25 vintage and the measured 8K drafted 162.7 tok/s exceeds my whole model, so the model is pessimistic. Exact. Refute: one 8K text, arms `@k2` vs `@k4`, stop if `@k2` is not ≥3 % faster. Reopens the `DEAD_ENDS.md:9` closure ("0.80 won all four profiles" from a CPU threshold sweep): new evidence is that the *threshold* is on a confidence that is inflated 7x at slot 3, so a sweep over it cannot find the optimum. Transferable to m5n (`m5n_wide_sched.hpp:226`, fixed 0.80 above 9 lanes) and Qwen4 (`q4_batch.hpp:204`).

**F2 — make the verify rows share experts (route-aware draft/row order).** Same file, `run_draft`: reject or reorder draft tokens whose implied route differs from the accepted row's, so the union stays near 16 experts. Ceiling from F1 arithmetic with marginal row 2,812 → ~1,500 µs: L=2 round 17.27 → 14.75 ms = **144 tok/s vs 123 (+17 %)**. Realistic **0-5 %**: needs a router predictor that does not exist, and every fusion attempt in this engine lost to register/code-size limits. Exact (verify decides every token). Refute cheaply: one `core/route_union.cpp` count on the 4 rows of one pass at 8K; **stop if unique experts ≤ 32**.

**F3 — Nano: turn suffix drafting back on.** `release/src/core/suffix_governor.hpp:26` and `m5n_wide_sched.hpp:8` default it off; the trie over the last 4,096 tokens exists with a measured-cost gate. First draft in Hy4.1's `core/hy41_copy_draft.hpp` measured 278.9 vs 217.8 tok/s on copy-edit. MEASURED acceptance on Nano copy text is 313/329 = 95 % (`release/work/ten100.xSt4H2/finalcheck.log:180`, build `60b8abcc`, 2026-12-28) but that is one 250K document copied ten times — do not tune to it. Exact; realistic +10-20 % on copy-heavy lanes, 0 elsewhere. Refute: `ten100` replay with `nano_suffix=true`; stop below +5 %.

**F4 — Hy4.1 copy index** (`VJ_HY41_COPY_INDEX=1`, `ee34b0b3`): 0.250 ms/round at 980K (ESTIMATE, `sprint-1227b/DECODE-LONG.md:9`) = 2 % of an 11.74 ms step, CPU-exact, unmeasured on cards. Small: take it only as a rider on F1's run.

## 3. Looks like a bottleneck, not worth work

- Multi-chat expert grouping in Hy4.1: the server serves one request at a time (`hy41_serve.py:49-57`); there is no batch to group. Batching is a rewrite.
- Draft depth beyond 3: `kMaxDrafts = 7` exists; joint acceptance of slots 4-7 is ~0.1 against 2,812 µs.
- Recalibrating the confidence head on its own: the gate is already lenient, so recalibration alone buys ≤1-2 %.
- Draft-step speed (1.34-1.44 ms): 3-slot form saves only 632 µs (`draft/work/NOTES.md:57`) and is partly hidden; DeepSeek closed the same lever (`DEAD_ENDS.md:35`).
- Qwen4 depth ≥24 chats and its 32-row tile: closed (`lanes/LEARNINGS.md:19,47`), no new evidence.

## 4. Could not check

No log of the 70-80 % bucket table. No per-round acceptance for `bab54646` itself (numbers are `1e9e7784`, 12-26). Marginal row cost at 1M unmeasured (only 8K); the 8K drafted 162.7 tok/s does not reconcile with CPU per-slot acceptance. No expert-union readback per pass. Nano/Qwen4/DeepSeek were delegated, so their numbers are second-hand. No shell or search, so file discovery was by folder listing — a calibration log I failed to name may exist.
