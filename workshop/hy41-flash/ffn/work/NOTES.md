## STATE 12-25 21:15: race A, nothing open
- @next REFUTED on the cards (raw5): exact, 258 to 266 us a step slower; forecast was 125 faster. Do not build it behind split_first2 either. No groups that poll or load beside a site.
- Serial trips inside the sites: counted, nothing to take out (RAW-RACE.md 21:1x). Only open thread: fewer lines per poll round (1024 asked, 416 different), which only a card run can judge.

## STATE 12-25 20:25: race A (raw decode, one row), worktree ffn/raw, branch hy41/ffn-raw
- Site split (one-row send64, 13.5 us; clocks MEASURED, parts DERIVED): own values 4.3 to 4.6, link 1.3 to 1.8, after the lines 4.1 (sums 1.5, meeting of the groups 0.6, serial finish 2.0), launch and end 2.7, cold code up to 0.5.
- Idea 1 @duo: contained in @mix (draft2), MEASURED 60 us a step there. Idea 2 @next: handed over, 125 us SIMULATED, waits for review and a card run. Then loop.py ffn CARD RUN, LEARN.
- Learned: (1) the simulator only knows a wait if all lanes read the same address with glc; otherwise the waiting group goes on at once and the time is several us too good. First @next time (15.6) was wrong for that reason. (2) Holding all 12 records in registers makes the site's own input 4.4 us late; 2 records are the most that stay below 1 us. (3) After the flag the product needs 4.5 us of arithmetic plus 1.7 us of waits for x.
- Next, not built: the same for split_first2 behind the ffn sites (41 pairs), only if @next gains on the cards; needs another group size (192 against 256 threads).
- Tools: work/raw-build.sh, raw-pack.sh, raw-lists.sh, raw-waits.sh, raw-replay.sh K; raw/tools/hy41_site_next_sim.py SITE LIN NEW [cases], always SIMT=1.

# STATE 12-25 15:00: lane reopened for "which drafts per pass"; the old handover follows below
- verify/policy.py, policy_extra.py, thr_next.py, rows_rule.py (.txt = results): policies on real acceptance, all tok/s DERIVED. Replay of spec1h en: 78 rounds, 1.449 accepted, equal to the card.
- core/hy41_draft_rows.hpp + tests/test_hy41_draft_rows.cpp (hy41/ffn-parts 792f6763): row choice; same choice as rows_rule.py in 3877 rounds. Not better than fixed 0.80 at C(4) = 17 or 15.3 ms; better at 8 ms.
- copy/: two prompts with repeated text (copyedit 460, toolloop 1023 tokens), no reference yet. When a plain arm has written 300 tokens each: python3 -B verify/match_judge.py LOG. Matcher header only after that.
- Disk: rows and join NOT deleted: rows is named in draft2's INBOX and my build scripts, join in split's scripts. The drive has 80 GB free now.

# HANDOVER, 12-25: lane ffn closed by the coordinator (new priorities). No jobs running, no card run waiting
## 1. +parts: shared down beside the choice
Branch hy41/ffn-parts (worktree ffn/parts, 32fc05c8, from hy41/synth 85163e4b), proof hy41_shared_beside_pick on hy41/ffn, switch **+parts** behind split_r2 (not with @join, prefold, forward, stack).
What: shared down (1.67 MB) runs beside the choice of the experts, whose launch is one group without weight bytes; ffn_out then reads routed_up only. Weights stay as they lie, 24 KB more per card.
Gain: 92 us per step, ESTIMATE, claimed before the kernel existed. SIMULATED (3d90b9a1ce3b): ffn_out 11.78 -> 9.24 us x 41 = 104; shared_parts 4.77 us beside a choice of 7.2 (MEASURED). NOTHING of it is measured on a card.
Proven on the CPU: 0 of 12288 output values differ (layer 14, four activations, with 16, 8 and 6 rows a group); FP check PASS, barrier check PASS (on the 16-row object); final object equals the simulated 8-row one.
With the earlier 16-row form only: 2,207,400 launches inside their allocations, wait test with lost card PASS, engine built.
MISSING: the same three for the final 8-row form (stopped in the queue): `setsid nohup bash ffn/work/parts-final.sh > ffn/work/parts-final.log`. Other layers than 14. Not joined with synth, no card run; whether the choice gets later beside the new launch is open (refuted above 0.5 us).
DANGER: the old engine in /srv/dev-bulk/builds/hy41/ffn/parts is renamed *.STALE-16rows. It starts 192 groups, the module needs 384: half of the shared rows would be missing. Rebuild engine and module from 32fc05c8 together.
Loop: ffn stands at CARD, the next step would be JOIN 32fc05c8.
## 2. Kernels for 2 to 4 rows
Objects /srv/dev-bulk/builds/hy41/ffn/rows/run-walk/{mod,down} (ALL.sha256), sources branch hy41/ffn-rows (worktree ffn/codepack). Every row has the bits of the one-row kernel.
us per launch, one card, MEASURED (ffn/work/cards/rows1.log, rows2.log, rows3.log):
| block | kernel | one row | k=2 | 3 | 4 |
|---|---|---|---|---|---|
| gate + q_a + kv_a, window | rows_q8s8a | 29.36 | 30.16 | 31.01 | 33.10 |
| the same, sparse | rows_q8s8a | 20.16 | 22.26 | 23.89 | 27.35 |
| out, window / sparse | rows_q8s16 / q8s8 | 24.17 / 13.05 | 24.80 / 14.41 | 25.54 / 15.08 | 27.44 / 15.57 |
| ffn_out | rows_lane8 | 10.71 | 13.21 | 13.85 | 14.87 |
| ffn_in, products only | rows_walk12 | 17.45 | 21.44 | 27.30 | 33.98 |
| down IQ4_XS | down_rows | 18.73 | 35.85 | 46.53 | 61.44 |
| down IQ3_S | down_rows | 17.58 | 29.47 | 40.91 | 49.02 |
| down IQ3_XXS | down_rows | 15.74 | 26.33 | 36.75 | 43.58 |
Card against simulator (MEASURED / SIMULATED): walk12 17.85/17.17, 21.44/18.96, 27.30/23.57, 33.98/26.94 = 1.04, 1.13, 1.16, 1.26 for k = 1 to 4; down IQ4_XS and IQ3_S at k = 4 1.32 to 1.38; down IQ3_XXS at k = 4 1.20. So multiply simulated k = 4 times by about 1.2 to 1.4.
Traps: q8s8a rounds in another order than the plain in4 kernel, so the in8 order must be on in plain AND verify step or in neither. Never lane12 or tile12 for ffn_in: the 8 groups of the BF16 router alone take 52 us (MEASURED; the simulator says 19.8, mechanism unknown). The q8s row kernels show a known FAIL in the barrier check (branch on an argument, the same in all waves); they ran in rows1.
WITHOUT a k-row kernel, as far as I know: attention core with index store, scan and merge (largest: +315 us short, +1077 long at k = 4, guess); values, q_b, k_b, query_norm (one-row base has lin, which has no k-row form); Engram rows / kv; layer 0 FFN; head for k rows (draft has its own).
EXISTS, NOT PROVEN ON A CARD: gate/up: mine, vj_hy41_gu_rows (today's layout, bits equal for IQ4_XS and IQ3_S only, forecast about 2790 us at k = 4) and balance's vj_hy41_gu_s64_rows (forecast 1877, needs the GuS64 weight order). Sites: synth's vj_hy41_site4_rows / rows64 (simulator, own time about 10 us for 1 to 3 rows, the link decides). Router and choice: plain2's split_first2_rows / split_pick2_rows (compiled; plain2 reports to you). List of distinct experts: dr_list on the host only in my branch; look at vj_hy41_rows_list in your own.
Largest items at k = 4 in the forecast (ESTIMATE, old base 8166 us): gate/up +2049, down +1073, two sites +980, attention +315 (long +1077). Step, ESTIMATE, old base, low / expected / high: short k=2 10249/10636/11373, k=3 12017/12732/14096, k=4 13879/14943/16975; long k=2 10683/11269/12179, k=3 12653/13765/15476, k=4 14713/16377/18930. Only source of step times: ffn/work/verify/launches.txt; ffn/work/VERIFY-PLAN.md section 0 is older (10:15).
Experts read at k = 2/3/4: x 1.62/2.16/2.65 short, 1.71/2.33/2.89 long (MEASURED unions). Drafts: threshold 0.6 to 0.7 on the product of confidences, at most 3 (ffn/work/verify/thresholds4.txt, ESTIMATE).
## 3. Rest
routed_up split over the cards: dropped, 0 to 80 us (DERIVED, TRIALS.md S3). L2 preload: card number is plain2's; my probe codepack/tools/hy41_warm_probe.cpp was never simulated to the end or run. Reference texts en, code, tool, de complete.
The sections below are older; where they differ, this one counts.

# Lane ffn — TAKEOVER 02:00 (Opus), read this first; older rounds below are history

## STATE 14:10, race S3
- routed_up split: dropped (TRIALS.md, S3). L2 preload: the card number is plain2's (coordinator), my probe codepack/tools/hy41_warm_probe.cpp is offered, not run.
- **+parts** (proof hy41_shared_beside_pick, 92 us per step claimed, JOIN class): branch hy41/ffn-parts, worktree ffn/parts, from hy41/synth 85163e4b. Files core/hy41_out_parts_step.hpp, ops/kernels/vj_hy41_out_parts.hip + _abi.hpp, module out_parts. Build /srv/dev-bulk/builds/hy41/ffn/parts (hy41_engine, mod, pack-parts.txt).
  Arm: today's base with +parts behind split_r2. Not with @join, prefold, forward, stack. Checks: work/parts-final.sh (lists, waits, code list), work/p1.log, work/parts-sweep.log.
- Reference texts complete (en, code, tool, de). Threshold for drafts 0.6 to 0.7, at most 3: work/verify/thresholds4.txt, told to draft and draft2.

## K-ROW KERNELS for draft and draft2 (13:05). Branch hy41/ffn-rows (worktree ffn/codepack) commit 68fdc219, proofs on hy41/ffn (ffn/src)
| product | kernel (k = 1 to 4) | source | arguments | object | proof, card run |
|---|---|---|---|---|---|
| gate + q_a + kv_a (+ index_k) | vj_hy41_rows_q8s8a_k# | ops/kernels/vj_hy41_rows.hip | RowsQ8sKA | rows/run-walk/mod/rows_k#.hsaco | hy41_rows_dense, rows1: this part holds |
| out | vj_hy41_rows_q8s16_k# (window), q8s8_k# (sparse) | same | RowsQ8sKA | same | same |
| ffn_in without the choice | vj_hy41_rows_walk12_k# | same, part 3 | RowsWalkKA, groups walk_grid(k), 192 lanes (k 3, 4: 384) | same | hy41_rows_walk, rows3: holds |
| ffn_out | vj_hy41_rows_lane8_k# | same | RowsLaneKA | same | hy41_rows_dense, rows1: holds |
| experts down | vj_hy41_down_rows_{iq4xs,iq3s,iq3xxs} (one kernel for every k) | ops/kernels/vj_hy41_down_rows.hip | DownRowsKA + DownList (dr_list) | rows/run-walk/down | hy41_rows_tiledown + hy41_rows_walk, rows2 + rows3: bits equal; time limit of IQ4_XS and IQ3_S missed, still 29 % cheaper than single rows |
| experts gate/up | vj_hy41_gu_rows_* | ops/kernels/vj_hy41_gu_rows.hip | GuRowsKA | rows/guc | NO proof, NO card run; bits equal on the CPU for IQ4_XS and IQ3_S. Works on TODAY's weight layout. balance's form is faster but needs the GuS64 layout |
Objects lie under /srv/dev-bulk/builds/hy41/ffn/. ABI: vj_hy41_rows_abi.hpp, vj_hy41_down_rows_abi.hpp, vj_hy41_gu_rows_abi.hpp. Examples of all arguments and address checks: tools/hy41_rows_probe.cpp, hy41_down_rows_probe.cpp, hy41_gu_rows_probe.cpp.
REFUTED, do not use: rows_lane12 and rows_tile12 for ffn_in. Barrier check: the q8s kernels show one vcc branch on an argument, the same value in all waves; they ran in rows1.
Accepted drafts, text tool (203 anchors): mean 2.961 of 7; share with at least 1 to 7 accepted 0.847 0.660 0.483 0.345 0.241 0.207 0.177 (work/verify/accept-draft_tool.npz).

## STATE 11:52, pause until 13:00 (BUDGET.md)
- rows3 done: walk12 and down IQ3_XXS HOLD, cause of the 55 us found (router alone 52 us). Table in TRIALS.md. No card job waiting.
- Running without me: draft_tool (pid 828114), then verify/next-texts.sh evaluates it, runs draft_de and evaluates that (log verify/next-texts.log).
- NEXT: (1) gate/up with k rows: ask the coordinator who does the card run, balance has kernel + proof (forecast 1877 us at k = 4) but no card run yet; do not build a second one. (2) renew the launch list of launches.py on the base of 7841 us. (3) threshold for the draft length from tool + de. (4) long text from position 1200 for draft2 (refrun.sh has context 512: must be raised). (5) small matrices with k rows: q_b, k_b, values.

## HANDOVER for draft, draft2, mtp3 (verify step with k rows), 11:52
Objects: /srv/dev-bulk/builds/hy41/ffn/rows/run-walk/{mod,down} with ALL.sha256. Sources: ffn/codepack, branch hy41/ffn-rows. Each row has the bits of the one-row kernel. us per launch on one card, MEASURED (cards/rows1.log, rows2.log, rows3.log):
| part | kernel | one row | k=2 | k=3 | k=4 | state |
|---|---|---|---|---|---|---|
| gate + q_a + kv_a, window layer | rows_q8s8a | 29.36 | 30.16 | 31.01 | 33.10 | done; other rounding order than today's plain step, so on in both or in neither |
| the same, sparse layer | rows_q8s8a | 20.16 | 22.26 | 23.89 | 27.35 | done |
| out, window / sparse | rows_q8s16 / q8s8 | 24.17 / 13.05 (k=1 form) | 24.80 / 14.41 | 25.54 / 15.08 | 27.44 / 15.57 | done |
| ffn_out | rows_lane8 | 10.71 | 13.21 | 13.85 | 14.87 | done |
| ffn_in, products only (no choice of 16) | rows_walk12, RowsWalkKA, groups from walk_grid(k) | 17.45 | 21.44 | 27.30 | 33.98 | done, live layout |
| experts down IQ4_XS | down_rows | 18.73 | 35.85 | 46.53 | 61.44 | done |
| experts down IQ3_S | down_rows | 17.58 | 29.47 | 40.91 | 49.02 | done |
| experts down IQ3_XXS | down_rows | 15.74 | 26.33 | 36.75 | 43.58 | done |
Arguments: ops/kernels/vj_hy41_rows_abi.hpp, vj_hy41_down_rows_abi.hpp (dr_list makes the list of distinct experts from the k x 16 choices).
Step, ESTIMATE, in work/verify/launches.txt (low / expected / high us): short k=2 10249 / 10636 / 11373, k=3 12017 / 12732 / 14096, k=4 13879 / 14943 / 16975; long k=2 10683 / 11269 / 12179, k=3 12653 / 13765 / 15476, k=4 14713 / 16377 / 18930. Built on the OLD base of 8166 us; today's is 7841, launch list not renewed yet.
Take step times only from launches.py. Forecasts of k-row kernels: the card needed 1.32 to 1.38 times the simulated time for down at k = 4.
ffn_in, 55 to 60 us already at ONE row (lane12, tile12): the 8 groups of the BF16 router, 52 us alone, all Q8 matrices 15 (MEASURED). Page cache refuted. Do not use lane12 or tile12 with the router in it.
Not there yet: gate/up with k rows (lane balance, vj_hy41_gu_s64_rows, proof written), attention with k rows (draft2), choice of 16 per row, list of distinct experts on the card, values / q_b / k_b with k rows. Site for k rows: split, built, no card run.
Accepted drafts: work/verify/accept_small.py DUMPDIR OUT.npz (interpreter /srv/dev/opt/faster-whisper/bin/python3 -B), chain.py for the length. Texts en, code: complete. tool: running, /srv/dev-bulk/builds/hy41/ffn/golden/new. de and one long text from position 1200 (wish of draft2) come after it.
Resume a reference text: work/verify/refrun.sh /srv/dev-bulk/builds/hy41/ffn/golden/new 64 draft_tool:/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32:200:all

## STATE 10:58 (after the restart). Card run rows2 done, nothing waiting on the cards
- rows2 (proof hy41_rows_tiledown, cards/rows2.log, rc 0, no errors, kernel log clean): bits equal everywhere, but all three claims REFUTED. Table in TRIALS.md.
- In work: walk12 = ffn_in for k rows with layout and walk of the live kernel (ops/kernels/vj_hy41_rows.hip part 3, rows/walk_build.sh -> rows/walk/mod). The probe has it as ffn_in/w, and two arms for the cause: ffn_in/8 (Q8 matrices only) and ffn_in/r (BF16 router only).
- gate/up k rows: STOPPED here. balance has vj_hy41_gu_s64_rows (k = 4: 1877 us forecast, mine about 2790) and writes the input of down_rows directly. My form stays in the tree as a check only (codepack 645f6730 and later; objects rows/guc, all five formats 0 spills, both checkers PASS; bits proven for IQ4_XS and IQ3_S).
- Down IQ3_XXS: built, both checkers PASS, bits not checked yet (rows/d5.log).
- Reference: draft_tool runs one position at a time into golden/new, log draft_tool2.log, saved after every position. If it stops: the same refrun.sh line goes on. Then draft_de. HY_KNOWN is not usable for this (batches give other values).
- Simulations go through ../../../sim.sh, compiles through light.sh, runs over 10 minutes through LONG=1 heavy.sh.

## STATE 10:15. Queue closed, nothing submitted, no process of mine running
1. k-row expert DOWN ready on the CPU for IQ4_XS and IQ3_S (34 of 41 layers): bits equal in 24 cases, barrier check and rounding check PASS (rows/down_check.log), page-cache model changes nothing.
   Simulator, k = 1/2/3/4: IQ4_XS 16.3/27.0/31.3/44.6 us (one-row kernel 16.7), IQ3_S 17.6/24.1/30.6/37.4 (17.6). ESTIMATE. MISSING: IQ3_XXS (layers 1 to 7, check which packed layout the live arm uses), card proof.
   Item 3 of the state below (15 spilled registers) is DONE. Commit 48a3162e says IQ3_S 37.8 us, but its source had cost constant 20 = 42.1 us; both formats use 11 now.
2. List of launches: verify/launches.py, VERIFY-PLAN.md section 0. Step at k = 4 short about 14.1 ms, long about 15.4 ms (ESTIMATE).
3. BLOCKED: reference texts tool and de (no long run before the restart), so the threshold 0.7 to 0.8 is still open; card runs of tile12 and down_rows.
4. NEXT: after the restart the two texts, one call each; IQ3_XXS form of down; gate/up with k rows once balance is done.

## STATE 09:53 (before a possible restart of the PC). Queue closed, nothing submitted, no reference run started
1. WHY k-row ffn_in IS SLOW: FOUND in the model (DERIVED, not yet confirmed on a card): address translation. In the row order a wave reads 64 rows 3264 (Q8) or 6144 (router) bytes apart = 51 or 96 pages of 4 KB per group.
   The simulator has no page cache. Private copy with one per compute unit (rows/tlbrun.sh, /srv/dev-bulk/builds/hy41/ffn/simset/tlb): 40 to 48 entries, 3 cycles per miss -> lane12 60.1 (k=1) and 60.8 (k=4); card 59.7 and 59.2.
   ffn_in one row, ffn_out one row, lane8 and 18 other kernels do not move (below 2 %). 64 entries: too fast; 32 entries: lane8 wrong as well. The 4 KB channels are in the standard model and do not explain it (18 to 20 us).
   CURE: rows of a tile of 64 block by block, [tile][block][row]: vj_hy41_rows_tile12_k1..4, bits equal, k=4 21.9 us with page cache (one row 17.2) = about 64 us per step and further row instead of 130. OPEN: the plain step reads the same weights,
   so its kernel (ffn_early / split_first2, lane split) must read the tiled order too, a change of addresses only, same bits; a second copy does not fit the cards.
2. pick failure: ffn_early has no failure exit and no peer wait; split_pick2 (live) writes experts 0..15, weight 0, valid slots on failure, no exit before a barrier, and its choice gives ids 0..511 also for NaN. Both safe.
3. k-row expert DOWN: vj_hy41_down_rows.hip, _abi.hpp, tools/hy41_down_rows_probe.cpp, rows/down_all.sh NAME builds and simulates, rows/per_launch.py prints times without host clock. Form dsim3: bits equal, k=4 45.1 us IQ4 (one row 16.8), 42.1 IQ3 (19).
   Lessons so far in TRIALS.md. NEXT STEP: committed form spills 15 SGPR in IQ3_S after moving the first barrier before the weight loads; repair, then rows/down_sweep.sh 11 20 30 45 (cost constant, groups end 6 us apart), then the finish (3.5 us).
4. Reference texts 3 and 4: draft_tool cut at position 329 of 420, draft_de never started: BOTH MISSING. After the restart: one text per call, through heavy.sh, above 20 GiB, not beside compiles (verify/ref34.sh has the settings).
5. Then: list of launches of a whole verify step for k = 2 to 4 against the base of 06:00 (8166 us, 122.5 tok/s).

## STATE 06:05: card run rows1 of the k-row dense products: REFUTED as a bundle, four of five hold
- MEASURED (cards/rows1.log, one load, one card, 100 launches, 7 alternating rounds): 735 us per further row for the five products at k = 4; approved claim 194, limit 323. REFUTED. All bits equal, nothing written outside.
- Without ffn_in: attn_in/8 1123 -> 1321, ffn_out 439 -> 610, out 882 -> 1010 us per step = 166 per further row (forecast 135). These three are taken (coordinator 05:58). ffn_in: old rule, 130 per further row, until cured: 296 for the five (DERIVED).
- ffn_in (vj_hy41_rows_lane12): 59.2 to 59.7 us per layer at EVERY k, today's kernel 17.5. Case for the simulator's owner: rows/LANE12-CASE.txt. Cause NOT proven.
- The approved 194 was read from the probe's clock in the simulator, which includes host time. The simulator's own table says 164 (135 without ffn_in): rows/fromjson.py. Always use the table (SUMMARY json), never the probe's lines, for forecasts.
- Card against simulator 8a40d2d72d96 per kernel, base and new: rows/card_vs_sim.txt (script card_vs_sim.py).
- Window gate in the in8 order (coordinator 05:45): an arm of its own, never silent; plain AND verify step together or neither; at most 3 times a one-bit nudge on the six short cases; goes into the next bundle that needs a nudge test, no run of its own.
- pick: both failure exits now leave experts 0..15, weight 0 (8d88e119, 4b76164a; CPU test only); note in the INBOX of synth, split, attn at 05:47. ffn_early does NOT have this fault: no peer wait, no failure exit, its last router group always chooses.

## STATE 05:39: dense products for k = 1..4 rows, built and simulated, no card run
- Branch hy41/ffn-rows in ffn/codepack: ops/kernels/vj_hy41_rows.hip, _abi.hpp, tools/hy41_rows_probe.cpp, 24 lines in hsaco_gates.txt. Not dispatched by the engine.
- Build `../../light.sh ../work/rows/build.sh`, checksums `rows/sums.sh`, probe `../../light.sh ../work/rows/probe.sh`, simulation `rows/sim.sh NAME` (from anywhere), registers rows/regs.py, disassembly rows/dis.sh.
  Real weights and activations: rows/real.py -> /srv/dev-bulk/builds/hy41/ffn/rows/real14.bin, real9.bin.
- Result (ESTIMATE, simulator, rows/sim3.log): 194 us per further row for out, gate, q_a+kv_a(+index_k), ffn_in, ffn_out at k = 4; before 920 by the rule. Bits equal to the one-row kernels everywhere.
- sim1.log is the first form (577 us) and prints MEASURED: that word is the probe's, the run was a SIMULATION. Since then the probe prints FORECAST in the simulator.
- Plan with tables: VERIFY-PLAN.md, sections 1 to 3 and 8.
### READY-CARDS: hy41_rows_probe, for the coordinator's review, NOT submitted
- One card, one load, k = 1..4 for all products, layers 14 and 9: `ITERS=100 /srv/dev-bulk/builds/hy41/ffn/rows/probe /srv/dev-bulk/builds/hy41/ffn/join/mod-next /srv/dev-bulk/builds/hy41/ffn/rows/mod .../real14.bin .../real9.bin`.
- No group waits for another group. One barrier per kernel, full exec mask, not in a loop (rows/barriers.log; its single "vector condition" per q8s kernel is a scalar compare of arguments, equal in all waves).
- Known limits of the probe: every launch reads the same weights again (up to 18.4 MB, larger than the 4 MB L2, so they come from memory); code is warm.

## Barriers of ffn_early / ffn_in, read in the object (answer to coordinator 05:15)
join/mod-next/ffn_early.hsaco, offsets from the kernel start; three waves (192 lanes).
| barrier | can a whole wave skip it? |
|---|---|
| 0xb1c (parts complete) | no: only the entry test lies before it (block < lanes/16, format, units); it is the same for all waves, and its exit is s_endpgm |
| 0xecc, 0xf30 (counter) | no: exec restored just before, branches only on segment number and router_groups (scalar, same in the group) |
| 0xf64, then 0x1854, 0x1c50, 0x1f2c (choice of the 16) | YES, waves 1 and 2, on purpose: `t >= 64 or flag == 0` jumps straight to s_endpgm (0x380C). No later barrier on that path. Wave 0 is then the only wave left |
A wave that has ended is no longer counted by s_barrier (GCN3/Vega ISA text of S_BARRIER, from memory: "waits on only the surviving waves"), so none of the seven can hang.
No path skips a barrier and later meets another one.

## 04:50 STATE: @ahead MEASURED and proven, ready for the best arm
- X@card@site@ahead: new token 8642 us token to token against 9571 and 9802 (@lean), prompt token 8351 against 8558 and 8588, all best logits bit equal. Table in TRIALS.md. @join is refuted, off.
- Engine /srv/dev-bulk/builds/hy41/ffn/join/merged3/hy41_engine 0a64ca5c, modules join/mod-next, pack list of synth's real16, script work/ahead-run.sh.
- Open: 174 us before layer 1 at new tokens. Registered files and pages, keeping the drive awake: together 45 us, not built in. RAM table of often used rows: hardly any hit in new text. Left: table part of layer 1 in RAM (about 8.9 GB, needs a decision on host memory), or read the rows of drafted tokens during the step.

## 04:20 STATE: @next and @ahead approved by the coordinator, card runs open
- Order: `work/ahead-run.sh guard next G1`, `guard ahead G2`, `few next`, `few ahead`, then `speed`. guard = two steps, the second recorded while the first runs, against @lean in the same load. Read status, EXACT, addresses, temperature after each. synth's speed run goes first.
- Engine merged3 (source 77046e69 or later): prints NEW and PROMPT tokens apart, the wait for rows per part (median, worst) and how long a card had nothing left to start.
- FIXED: the loop that waited for Engram rows in @ahead had no time limit if a read never came back; now 2 s, then die() takes the step back.
- Never pass --out in these runs: then steps with new tokens are dumped and not recorded ahead.
- site/site4: old source (before 273978f4) and new give the same memory after every group, 216 cases, work/site-versions.log; the control is found. Card code: 3 branches differ, nothing else.

## NOW: HOST GAP (@next, @ahead), 04:02
- State: branch hy41/ffn-codepack 966d07e9 (contains synth c3229729 with attn's @card). Engine merged2 41aa44d7, modules mod-next, script work/ahead-run.sh. Handed to synth for the run after real17 (its INBOX 04:02).
- MEASURED next_one: one step of @next (engine 2ebc704c, without @card/@join) rc 0, 1701 addresses, recording 17 us between the steps. It is one step: recording WHILE another step runs has not been on the cards, and no speed is measured.
- @card with @ahead: the copy at the head takes only embedding and rope; Engram rows arrive later and are read from host memory. Test: real_arms with the ending @card@ahead.
- Left to do: coordinator checks READY-CARDS below, synth runs @next in pairs, then @ahead with one step first.
- Problem, MEASURED: 370 us per token outside the cards for prompt tokens, 1321 us for NEW tokens (real15best, case a), because 65 table rows are read before the step. The median of the short cases hides that.
- core/kfd_ahead.hpp: next window recorded into free ring slots and the other half of the kernarg slots while the last one runs. Headers stay invalid, write_ptr does not move: nothing can start before the release, no barrier signal is needed. An aborted step takes the recorded one back (die() does it first).
- @next: whole list released after all rows are read. Cards wait for each other as before. @ahead: five parts that end before the Engram layers 1, 11, 21, 31 (idea and io_uring code from hy41/synth-ahead). Both: embedding table in RAM, 376 MiB more.
- The host still picks the token: every Engram row number depends on the new token, so handing it from card to card would save only the embedding.
- CPU proof work/ahead-cpu.log. Positions 0 to 4200 patched = fresh. Address rule only up to 2047 (as in the engine before). Long context with stripes (from 190464) is refused.
- site and site4 also read `failed` once per wave now; same arithmetic instructions, barrier check PASS. New files in builds/hy41/ffn/join/mod-next.

### READY-CARDS (rule 7): @ahead, for the coordinator to check before its first run
A step reaches the cards in five parts. Every part contains the same exchanges on all three cards, so no card waits for something in a part that is not released. CPU model with real lists, last part as late as possible: complete; stopped after 1 to 4 parts: nothing left waiting; one card without its part: the other two end by the 200 ms limit with a status. Log work/ahead-flow.log.

## NOW: site joins (@join), 03:25
- Code: ffn/codepack (branch hy41/ffn-codepack), core/hy41_site_join.hpp. 42 x out+site ffn (vj_hy41_q8s_site8/16), 37 x ffn_out+site attn (vj_hy41_ffn_out_site). 621 -> 543 launches. The matrix part is one function per kernel (q8s_site_publish, out_site_publish), so lane split can replace it.
- Conditions of the coordinator: (a) election and failure flags through readfirstlane; (b) tools/hy41_barrier_check.py: 10 barriers per kernel, none with a partly masked wave, none in a loop. site4 (in use) has 3 leaving branches that are decided per thread; (c) tests/test_hy41_site_join.{cpp,py} (79 pairs, bits equal, lost cell), test_hy41_site_join_flow.py (real lists, 8 slots, lost store, two broken controls found), test_hy41_real_arms (addresses, cached = fresh); (d) first launch of EVERY list sets the counters to zero; (e) proofs/hy41_site_joins: 126 us DERIVED + 145 us ESTIMATE.
- card_gate refuses the proof for a speed run (half of the forecast is an ESTIMATE, DERIVED alone is under 200 us). Do not relabel it.
- join_one rc=0, status 0 (03:28). Start: work/join-run.sh one NAME (one step, status only); ab NAME = paired arms, needs the gate. Build: /srv/dev-bulk/builds/hy41/ffn/join (mod-run, hy41_engine).
- ffn_in and all split reads belong to lane split since 03:25.

Lane ffn now also owns flow's wait-free layer design (flow/work/LAYER.md; do not edit flow, copy into ffn/src). Goal: router + shared expert + sites 3350 -> 660 us per step.

## Split of the block (MEASURED: core/work/trace1.log by work/split_trace.py; shares DERIVED)
| part | us per step (slowest card) | per launch | reading at 881 GB/s | launch ~2.9 us | wait for slowest card |
|---|---|---|---|---|---|
| ffn_in | 1248 | 30.4 | 11.5 MB = 13.0 us (shared gu 3.34, routed_down 5.01, router BF16 3.15) | 2.9 | ~3 % |
| ffn_out | 541 | 13.0 | 6.68 MB = 7.6 us | 2.9 | ~2 % |
| site_ffn / site_attn | 802 / 757 | 17-18 | 0.39 MB = 0.45 us | 2.9 | 5-9 % |
- PCIe per site 2 x 16 KiB: ~2.7 us on x16, 4.8 us on the x8 card (DERIVED). Choice of 16 experts at the end of ffn_in: 5-7 us (kexp, MEASURED 21.7 without, 26.3-28.7 with).
- 660 us = 15.7 us per layer. Replicated reads plus four launches alone are above that: needs split reads AND fewer launches.

## Largest avoidable share: cold code
- MEASURED work/cards/ffn4.log: with data and code swept from the caches a site takes 16.15 us, data only 10.48, warm 9.6. ffn_in +5.0, ffn_out +2.1, expert launches +0.6 to +1.2.
- MEASURED trace1: site_attn of layer 0 has no peers and still takes 17.2 us. So the exchange is not what makes sites slow. "Cold code closed" in STEP4.md only covered GTT vs VRAM placement.
- DERIVED ~750 us per step in this block. tools/hy41_icache.py: 50-58 KB of code per layer, 32 KiB instruction cache, 31927 lines fetched again per step; packing alone does not lower that count.

## Work in progress: worktree ffn/codepack, branch hy41/ffn-codepack (from hy41/core 358bd59e)
- core/kfd_code_pack.hpp + Device::pack_loaded_code: all kernels of an arm in one buffer; finished waves (s_endpgm -> tail) load the next kernels' code into the L2. No arithmetic instruction changes.
- CPU PASS: work/code-pack.log (tests/test_hy41_code_pack.py, 31 real kernels against llvm-objdump). Proof: src/proofs/hy41_code_pack (ESTIMATE 421 us per step).
- Engine: --code-list FILE, cases NAME, NAME@pack, NAME@tail in one load; code now loads before the queues start (crash rule 10); EXACT lines compare best logits bit by bit.
- Binary /srv/dev-bulk/builds/hy41/ffn/codepack/hy41_engine, modules in its mod/ (copy of core's, sums checked), list pack.txt.
- Results (TRIALS.md 03:01 and 03:07; proofs hy41_code_pack, hy41_site_code_lookup): exact in every compared step. @site: -144/-148 us on the cards, whole token -122/-279 us (short). Tails everywhere at 1200 tokens: -192 us on the cards. First proof REFUTED against its 200 us line, second NOT PROVEN (heat guard stopped pack_ab2, long@site missing).
- Do not repeat without the coordinator. Open measurement: long@old against long@site in one load, best inside synth's next combined run.
- Learned: only the sites gain from warm code. ffn_in gains nothing, although ffn4.log showed 5 us between warm and cold. A site is still ~16 us stamped (stamp itself ~1.5-2 us) against 9.6 warm alone; the cause of the rest is unknown.
- flow's wait-free Half B: judge.py books 0 us, at most 566; adds one launch per layer. Not built.
- Next idea: remove the site launches (out_site + attn_site, CPU-proven, up to 79 launches); needs the coordinator's review of their waits.

## Doubts
- core tests/test_hy41_q8s_arm.cpp has only pass 0 and guards parse_switches/fused_arm with `if (pass)`: its "765280 launches 0 differ" seems to have tested the plain arm, not q8s.

---

# Lane ffn, 2026-12-25 — post-restart handoff

Branch hy41/ffn, no push. Read COMMON.md especially CRASH OF 2026-12-25 first. No FFN GPU jobs pending. Only via card.sh after full allocation proof on host per actual device, peer inbox only, first new TP3 program one step + status then stop. VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1. Coordinator merges. Flow owns one/two-launch joined layer, FFN owns all sites, router and shared expert; dsexp experts. No STATUS while OPEN.

## Correct baseline
- Synthetic step8 screened +site4+early MEASURED 12070→11843 us / 42148→41908 us at 1000+, all 132 bit-exact. ONLY these two switches cleared by this comparison. +slice+heads combo at 9871/10695 changed 43/64 tokens respectively and cannot be used as correctness baseline. Real-model pair still needed. Both switches in synth 15e9fd1f or our 447639f5, handoff already sent. Best exact stamped short/long sites 1558/1627 us vs 200, ffn_in 1251/1245 vs 294, ffn_out 478/478 vs 166, all OPEN. Cold code issue closed: proofs/hy41_ffn_fetch/STEP4.md. +forward slower (step5), +units rejected, tp8 both joins rejected, don't repeat. See TRIALS.md.
- site4_stage / site4_plan in core/hy41_site4.hpp packs fn [8][3072][4], 79 peer-ending sites, original openings/closes retained. Extra 29.625 MiB/card for A/B. 948 guarded real pairs bit exact vs original <=2.01e-7 double. early router-first permutation in core/hy41_ffn_early.hpp: 41 replacements. Real guarded BF16/F32 16 cases bit-exact <=1.90e-7. Build and emulator switches in tools/hy41_ffn_build.sh, tests/hy41_ffn_emu_run.hpp.

## Current work: output plus next site, bundle ONLY
- 7db24860 (HIP 896d4437, registry f130b83b), proof hy41_ffn_out_site. core/hy41_out_site.hpp after site4_plan: out_site_pair(out,site,counters,fused), expect 37 same producer layer labels (weights of next layer), outer barriers mandatory, zero 32 B counters/card before each arm. No +forward. vj_hy41_ffn_out_site tiled, 128x128 threads. Before any dispatch use out_site_check on actual descriptors with rank-specific allocations and SynthGuard exact mailbox offsets (nested SiteKA, only tx may be remote). Callback rejects missing/truncated spans, wrong rank and any tx/rx outside intended inbox. This helper is NOT automatically wired in a card tool. No hardware run until synth host integration + CPU proof and status smoke. Sent conditional handoff to synth, flow, attn. DERIVED incremental 99.53 us only vs accepted site4. No standalone job.
- B=/srv/dev-bulk/builds/hy41/ffn/round11. From src ../../light.sh bash ../work/os11.sh and os11cpu.sh. Build registry check11.log, os2.log: 64 VGPR/64 SGPR/20956 LDS/6876 text/no spills. MEASURED real weights all11c.log 37 edges 444 paired cases bit exact <=1.94e-7 vs double. cpu13.log adds failed peer, 18-span omission and planner tests. Replay all13.log: MEM=480M ../../heavy.sh env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 19 ionice -c3 python3 -IB tools/hy41_site4_real.py $B/os_test ../../math/work out-site. Earlier all11b stopped by system crash; no credit. tests/hy41_out_site_emu.hpp is single-rank prefilled peers, not an engine dispatcher. Whole-step CPU needs peer cell setup before elected retries.
- Next: largest gap sites. Avoid all-grid persistent waits (flow/work/LAYER.md), naïve one-row prefetch (proofs/hy41_ffn_site4/FUSION.md) and generic early sends (+forward failed). Explore moving the HC terms independent of the partial into the preceding projection launch, keeping exact sum order and fast native projections. No tuning or solo tiny tests. See corrected prices in 22d00157 proofs/hy41_ffn_out_site/STEP8.md. Cache warming alone worth only 72.68 us across 79 sites; do not test. For a structural split, producer can compute A[8] and folded coefficients [8][3] once per lane (128 KiB scratch/card, layout [32][1024], 32 adjacent lanes coalesced). Stage as extra independent groups of native projection, before the existing barrier, NOT another launch. Consumer must read FP32 intermediates and preserve the original 32-lane sequential reductions; all tx still follow valid local partials. Re-price against step8 exact combined arm; 2.532 us per edge net required over 79 sites or 4.762 us over just 42, after extra reads/writes. Not yet proven or coded.

- Final all13.log PASS rc=0 at 7db24860: 37 sites / 444 exact, 1.94e-7 worst, all negative checks enabled. out_site11.log consolidated. No FFN background job. 22d00157 price correction supersedes old card_gate 204 us for planning.

## Round 2 — quartet CPU candidate, no GPU credit
- Proof 3abff5a6, implementation d18358ff. Keep site4+early as exact baseline. After site4_plan call site_quartet_plan(x) on all 79, same packed weights, addresses and sync, 8 groups x 512 threads. No out_site on same edges. Register vj_hy41_site_quartet tiled and compile vj_hy41_site.hip -DVJ_HY_SITE4 -DVJ_HY_QUARTET using ordinary site flags. SynthGuard must enforce 512 for this symbol only, otherwise identical to site4. Sent to synth/attn/flow. Hardware timing pending, history near zero; no standalone trial. No FFN background tasks. CARD GUARD point 5 applies; never clear a block or change lane.
- From src ../../light.sh bash ../work/quartet.sh quartet site4 site out_site and ../../light.sh bash ../work/quartet-cpu.sh. B=/srv/dev-bulk/builds/hy41/ffn/quartet, run tools/hy41_site4_real.py $B/test ../../math/work through MEM=480M heavy.sh nice/ionice single-thread as above, no out-site arg. all.log PASS 948 exact <=2.01e-7; quartet.log consolidated. Strict and registered HSACO SHA e72074b0a92764df. Merge gate passed. No tuning before TP3 data. Step9 was already queued before this arm, so look for it in later tables.
- Next prioritize largest exact gap from newest TARGETS; moving independent A and fold to the preceding projection remains a different structure if quartet is refuted. Keep current projection untouched in control. dsexp supplied its own switch-local plan to synth for small experts after our warning about global A/B state and mixed layer 15. Do not copy all of hy41_ffn.hpp into synth: synth uses grid 240/23/180 and our defaults are 120/18/120.

## Round 3 — prefold alternate, CPU only, no outstanding FFN jobs
- New exact synthetic baseline synth step9 c7b3a121 ffn+dense+screen+site4+early+q480+engram short/1000+ 11651/41730 us 85.8/24.0 tok/s (32.8/9.2 percent floor). All 132 bit-exact. Sites 1629/1654, input 1255/1253, output 489/484 vs targets 200,294,166. Synth has staged quartet for a future combo; look for actual +quartet at step10 or later; not in step9. No unsupported credit from +slice or +heads. New guard COMMON.md CRASH points 5,6: coordinator alone clears and handles hangs, no lane resets.
- 6b4d5a2e proof, 0432941a + b14ebe5d + 81fbe887 opt-in prefold: move 8x1024 independent HC terms into projection prefix groups then read 128 KiB scratch from the following site. No added dispatch. Exact 79 peer pairs only, NOT compatible with quartet, out_site or forward. Use core/hy41_prefold.hpp prefold_list after site4 mapping with dedicated 128KiB per rank, same barriers. Allocation guard MUST check each restored native Q8/site4 descriptor including exact mailbox offsets and actual dedicated scratch. No GPU clearance. Sent to synth, attn, flow. Price 106.65us vs step8 site4, history zero, only bundled.
- B=/srv/dev-bulk/builds/hy41/ffn/prefold. From src ../../light.sh bash ../work/prefold.sh 8 12 24 site (and EMU=1). prefold-width.sh via light.sh: 10 full ABA grids on real Q8 blocks, worst 1.33e-7 vs double. tests/test_hy41_site4.cpp -DHY41_EMU -DHY41_TEST_PREFOLD link $B/{8,12,24,site}.o plus quartet/site4.o. light.sh single-thread nice 19 ionice -c3 python3 -IB tools/hy41_site4_real.py $B/test ../../math/work prefold: all-light.log 948 exact using prefix-only groups then full site, worst 2.01e-7. tests/test_hy41_prefold_plan.cpp C++20 standalone lists.log. check.log registered builds match hashes; prefold.log consolidated.
- Next compare quartet MRI, not a second local job. Revisit site in input using consumer-specific publication only if a real payload beyond one weight row and no grid spin can be shown. Flow owns the full joined schedule.

## Round 4, supersedes earlier baselines — step10 MEASURED
- REJECT quartet (proof result 3e9caf36). Best exact synthetic ffn+dense+screen+site4+early+q480+engram+grids 11454/41598 us short/1000+, all 132 exact. Quartet adds 11/13 us on top; do not retry. TARGETS sites 1591/1629 vs 200, in 1267/1268 vs 294, out 481/484 vs 166 OPEN. Real first8 core separate arm 10816 us/token whole, short/1200 golden reported PASS. No FFN GPU or CPU tasks left.
- Prefold integrated in synth for later bundle; check latest INBOX and step11, no credit until exact. CPU integration tests/test_hy41_prefold_synth.cpp via TMPDIR=$B ../../light.sh g++ -std=c++20 -O1 -I../../synth/src -I. tests/test_hy41_prefold_synth.cpp -o $B/both and ../../light.sh $B/both (B=/srv/dev-bulk/builds/hy41/ffn/prefold). See both.log. ab545c7f diagnostics helper must keep prefold scratch producer/consumer in same comparison if using rollback. dd852c08 out_site_list merges 37 FFN outputs with sites and checks exact original mailboxes via callback; tests/hy41_out_site_emu.hpp emu_out_site_rank supplies delayed peer send/retry; caller classifies symbol as site. 408 complete lists through synthetic planner. Not actual dispatch clearance. Real os11cpu.sh via light passed sticky and delayed cases, log round11/delayed.log. Sent handoffs.
- 9795c6de fixed12 DISPROVED <40 us, never implement on this evidence. See proofs/hy41_ffn_fixed12/budget.py and NEXT.md: standalone replicated reads already exceed targets, even peer payload needs half hidden. Next look for different producer placement, no repeated +forward or assumed gains from serial fold. Site inside ffn_in remains unresolved. Only coordinator handles CARD GUARD and resets.

## HUNG CARD 01:39, CPU only
- synth/work/cards/step11.log: CARD GUARD refused step11 before admission; no FFN card run. Coordinator handles restart. Active CPU work proof a72efd47, extension of output-site to 42 attention projections. Work/attn-site.sh from src through light, logs as-build{1,2,3}.log, B=/srv/dev-bulk/builds/hy41/ffn/attn-site. CPU harness/host plan still needed.

## HUNG CARD — round 5 restart handoff 01:42
Coordinator says save now. No GPU work. New attn_site proof a72efd47 price 68.04 us bundle only, a7ffc502 + 7a7d09d6 + latest commit. 42 attention projections elect FFN sites, combine with 37 out_site via core/hy41_attn_site.hpp attn_site_list then out_site_list. CPU full schedules PASS 408 lists/32232 combined joins vs synth 0cd187d6, B=/srv/dev-bulk/builds/hy41/ffn/attn-site/lists.log. FIRST after restart: check work/as-build5.log for strict all widths exit 0 and rerun from src ../../light.sh bash ../work/attn-site-cpu.sh (real2.log terminated rc143 after layer1 PASS; need layer30 too). If needed run ../../light.sh bash ../work/attn-site.sh 8 10 11 21 22. Check 8.hsaco identical to round11/os.hsaco. Next register 4 new modules, regenerate gates, emu integration, send to synth only after all PASS. No clearance yet. See TRIALS.

- Update 5751a411: as-build5 rc0 strict all widths and original 8.hsaco identical. Only rerun CPU test after restart, no pending background tasks.

## READY-CARDS — progress evidence only; HUNG CARD hold remains, NOT authorization
- a21440fb tests/test_hy41_site_progress.py; CPU log ffn/work/site-progress.log. PATH=/opt/rocm-6.4.1/llvm/bin:$PATH python3 -IB ../src/tests/test_hy41_site_progress.py /srv/dev-bulk/builds/hy41/ffn/attn-site (from work). Reads the actual five HSACOs. MEASURED metadata 64 VGPR, 38 or 64 SGPR, 20956..28444 LDS, 2/3/6 waves/group, zero spills. DERIVED 180/120 slots on 60 CUs. 128 real groups/rank; only the 16th finisher of each tile can wait, never more than eight per rank, so even nine slots suffice. All producers send before receiving; all successful peer receivers publish local sums before local wait. vj_hy41_cells.hiph:38 limits both waits to 5000000 clock ticks; vj_hy41_site.hip:228,253 set sticky status and exit. CPU progress model PASS 36 TP3 schedules with candidates first and tile-first, full occupancy, 60 and 9 slots, normal and lost peer. Model, not timing or emulation of GPU memory ordering. Coordinator review still required, no card run.
- Coordinator stop 01:41 still in effect; no long builds or tests started. After restart rerun attn-site-cpu.sh, registry + emu integration as in round 5. No FFN tasks left running.

- Round 7 READY-CARDS evidence supplement only: site-progress7.log supersedes site-progress.log, same five hashes. CPU model completes also at 8 slots with true election, rejects a simulated broken schedule where the first group in each tile waits before election and starves producers. Both compiled wait sites show clock reads, 5000000 constant, unsigned compare and following dword store (signature only). HUNG CARD stop remains. No builds or GPU jobs, layer30 replay first after coordinator restart.

- Round 8 HUNG CARD hold unchanged. c3db7729 CPU geometry oracle tests/test_hy41_site_geometry.py, site-geometry.log PASS relative offsets for 5 widths and 40 tiles; not a substitute for real replay or device VA validation. No long builds/tests or card jobs. Next step after restart remains attn-site-cpu.sh.

- Round 9 HUNG CARD hold unchanged. eded0f57 staged the four tiled gate entries and tools/hy41_ffn_build.sh ONLY=attn_site10/11/21/22. Syntax and prebuilt symbol match PASS only. IMPORTANT: generated hsaco_gates.inc now stale; after restart run OUT=$B ../../light.sh tools/hy41_ffn_build.sh gates from src and rebuild modules + relink before any use. Do not launch an old binary. Layer30 real replay and emulator dispatcher still required. No jobs running.

## READY-CARDS — 01:53 restored by coordinator; review of new joins still required
- No FFN GPU jobs or background work. Step11b submitted by synth, read results when available. Proof a72efd47: attn_site 68.04 us, FFN out_site 99.53 us vs existing site4, total 167.57 us ONLY as part of a larger whole-step bundle. Sent to synth for the next available combined test, not standalone. Whole-step status smoke first; user still needs in-step short/long exact.
- eded0f57 gates regenerated and registered 5 modules rebuilt (same hashes as site-progress7.log); emu integration 889bd95b and ffn_emu 99 PASS. Actual lost peer tests 49261809 layers 1 and 30 both PASS; B=/srv/dev-bulk/builds/hy41/ffn/attn-site, lost.log, lean.log, check.log, binding.log, merge-final.log. Summary ffn/work/attn-site.log, progress site-progress7.log. No hardware run for these joins until coordinator reviews rule 7.
- See proofs/hy41_ffn_attn_site/INTEGRATION.md for full integration. SiteBinding per rank (e03e4480) and tests/test_hy41_prefold_synth.cpp with -I../../synth/src -I. (390f1b08), 408 lists, 64464 bound replays. Real CPU from src ../../light.sh bash ../work/attn-site-cpu.sh uses guard release after each case, no heavy.sh required. Existing module build targets are NOT a card program.

## Step11b, 01:55 — supersedes step10
- MEASURED SYNTHETIC TP3 ffn+dense+screen+site4+early+engram+grids+q8exact, 11154/41261 us short/1000+, all 132 byte-identical vs q480. 89.7/24.2 tok/s, 34.2/9.3% ceiling as printed in log. TARGETS sites 1640/1720 vs 200 largest FFN gap, input 1272/1275 vs 294, output 488/490 vs 166, OPEN. +prefold refuted at 76/13 saved, no clean combination with q8exact; do NOT adopt. +iq2 changed 48/60 tokens, rc3. See proofs/hy41_ffn_prefold/STEP11B.md and site-step11b.log.
- 91ff5e16 site4-only dependency and core planner replay tests/test_hy41_site_core.cpp (-I../../core/src -I.), e791e884. 0aa8c74a tests/test_hy41_prefold_synth.cpp --q8exact at synth 997c280f; both pass with mock allocations only. COMMON.md point 8: detached setsid nohup for card jobs.
- 01:59 c73a1093 requires actual packet barrier at SiteBinding::dispatch last argument. binding3.log PASS synth q8exact+grids and q480 each 408 lists/64464 bound/13464 rejected and core planner 60 lists/4740 joins. No actual card VAs. No background jobs. Next: coordinator review before synth integration, check latest baseline, no more serial folding; use same-rank producer+site totals for future forecasts.

## 04:53 Verify step, CPU phase finished: VERIFY-PLAN.md
- k-row step ESTIMATE, short: k = 2/3/4/6/8 11697/14633/17484/23001/28357 us (one row 8642 MEASURED). Accepted drafts of 7 MEASURED on two texts: 2.08 English, 3.05 code.
- Expected gain with length by confidence 0.8: +5 % / +19 % with today's draft step, +20 % / +37 % at 1550 us. k = 8 always is slower than plain decode.
- Engram rows of drafted tokens are known only when the draft ends: the wait before layer 1 stays, once per round.
- Queue test of @ahead at the merged3 source (77046e69): PASS 6000 steps, broken control found (ahead-queue-merged3.log).
- accept_small.py needs a numpy with OpenBLAS: /srv/dev/opt/faster-whisper/bin/python3 -B (2 minutes a text instead of about 30).

## State 12-25, @poll1
Commit 0aaa1f6a on hy41/ffn-trips, handed over (draft2/work/INBOX.md). Logs poll1-final.log, scripts poll1-*.sh. loop.py stands before PROVE: the gate wants 50 us, forecast is 40. No job running. @poll2 not built (barrier on the critical path).

## State 12-25 23:2x, @trips2
f49192b2 on hy41/ffn-trips, handed over; loop.py: JOIN. Tools in ffn/work/trips2: crit.sh NAME FLAGS (split_last with the cells arriving 1.0 us after the last one was sent, the number that counts), hc.sh, q.py (PAR="fetch=100"), ls.py (LS_PAR), fetch.sh, cpu.sh, bits.sh; builds in /srv/dev-bulk/builds/hy41/ffn/trips2. SIM_PAR has no effect in these scripts.
Tried, split_last: 8 or 10 rows ahead for all groups 13 to 16 us (slower), shared rows 1 ahead 14.0 to 14.2, 3 ahead 13.8 to 14.4, routed_down 8 / 6 / 4 / 3 ahead 14.3 / 14.1 / 13.8 / 13.6 (chosen), today 16.5. ffn_out: all 12 or 13 rows at once 11.2, 8 / 6 / 4 / 3 ahead 10.26 / 10.27 / 10.35 / 10.7. q_b+k_b+norm is limited by card memory.
Not built, needs the coordinator's yes: take the router cells first, choose, then take the u cells (second wait in the same single group). ESTIMATE up to 2 us a layer, and a failure would be seen after the experts are written.
No job running.
23:4x: @trips2 modules now 47 and 46 registers (d555bd3b, proof 54cb2d5a, folder trips2/hand48); ALWAYS run hsaco_gate before a hand-over. @trips3 DROPPED: 17 us a step SIMULATED, 10 after the factor; bound with free u cells 36 / 21. Kernel kept in ffn/work/trips2/split_last-trips3-wip.hip, log ffn/work/trips3-dropped.log.
No job running.
12-26: SPREAD tails (branch hy41/ffn-tail) and ffn_out loop (hy41/ffn-trips) handed over. Simulator copy ffn/work/cold/sim: fetch>0 = every wave waits that many cycles for a new 64-byte line; 966 GB/s with 150 to 200 fits old and straight ffn_out (one1), not lin_qk of index layers (too high), out l16 (too low), split_last (too high). split_last with a loop for the Q8 rows: 12.1 KB, no gain.
No job running.

## 12-26 cold code, launches not limited by card memory (base eng17, trace8)
- q_b+k_b+norm with one copy of the record code (7.3 -> 4.4 KB): DROPPED. SIMULATED 0.8 to 0.9 us a launch slower even with cold code charged. The longest wave counts, not the bytes: a register rotation makes each record wait for the next one, and code shared between the two kinds of groups was not on the longest path.
- Lesson: fewer bytes help only where one wave runs through the same code several times (ffn_out).
- Log work/cold/cold-rank.log, source work/cold/qk_loop.hip and qk_loop.patch.

## 12-26 Four small prefill launches (branch hy41/ffn-small, small64a, card 0, 64 rows, bit-equal)
us a launch, MEASURED today -> new | SIMULATED new | measured / simulated, today and new
- index store 222.4 -> 20.3 | 13.4 | 2.18, 1.51
- plan 48.7 -> 9.0 | 7.0 | 1.45, 1.28
- query norm 35.7 -> 14.3 | 8.3 | 1.40, 1.72
- top 16 28.0 -> 8.3 | 7.7 | 1.29, 1.07
Whole list of a batch: 7025.8 -> 1371.1 (positions 0..383), 6932.5 -> 1372.2 (1536..1919): 87 to 88 us a token. The factor of today's kernel must not be carried over launch by launch (-29 to +30 %), only the sum fitted.

## 12-26 Prefill lists handed in ahead: analysis only, nothing built
Today every list is written while the cards stand still: MEASURED 650 to 785 us before list 1 and 570 us before list 2 of a batch, 19 to 21 us a token at 64 rows.
Needed from the decode branch (hy41/draft2-i): core/kfd_ahead.hpp (109 lines) whole; its state in the queue and the ahead_* calls (core/kfd_device.hpp, at most 23 lines); in core/kfd_runtime.cpp the refusal in enqueue_kernel when the window is closed or holds 900, the INVALID header, the guards in the other publishing calls. NOT needed: code packing, VJ_QUEUE_FLUSH, check_local_probe, which are most of its 184 new lines there.
Limit in flight: a list is recorded into free ring places with INVALID headers and into the other half of the argument slots (1024 of 2048). The card reads only up to write_ptr, and write_ptr moves only in ahead_release, which refuses while the list before has not signalled its end. So at most one list of 900 launches and its end barrier is in flight, as today; the second one is only written. After a fault ahead_abort takes the recorded list back, it can never start.
In the engine: list 2 recorded while list 1 runs, list 1 of the next batch while list 2 runs, release only when all three cards have ended, as today. The engine builds the next batch's lists ahead already (--ahead). While a window is open no upload or download may use the queue, so the last list of a text and batches whose logits are read stay as today.
Gain at most the 19 to 21 us; ESTIMATE 15 to 19 after the cost of releasing (not measured in the prefill). That is below the line of 30 us alone, so only as part of a bundle. Decode stamp: to be checked after the merge.

## 12-26 Can neighbours in the engine fill the gain of the small launches? No
Launches of one queue never overlap (COMMON.md, MEASURED by lane flow), and the engine sets a barrier on every launch whatever the list says. The savings add up in full: 90.7 us a token (DERIVED from trace64a), one card 87 to 88, whole engine 77 to 81. An earlier version of this section said query norm hides 4 us beside index store: wrong. That sentence also stands in the first line of small1920a.log.

## 12-26 small1920a: KEEP (MEASURED, three cards, 1920 positions, 64 rows)
exact64 2863.4 / 2862.0, same8 2289.0 / 2290.5, same8small 2211.9 / 2210.0 us a token (forwards / backwards): 77.1 / 80.5 less, all last logits and caches equal bit by bit, RAS unchanged, junction 78 C, 1725/1140 MHz, 200 W (card 2 showed 1606 MHz at least once). Steady 2215.2 us a token = 451.4 tok/s. Forecast 80 to 88: one direction 3 below it. The 10 % between card lists and engine are NOT explained.

## 12-26 DEAD END: prefill lists handed in ahead (--ahead64)
Too many runtime lines (about 250) for 15 us a token. Decided by the coordinator, the form with three writing threads as well. Patch kept: ffn/work/ahead/draft-runtime.patch, not compiled.

## 12-26 Whole-step trace for any way, prepared (hy41/ffn-trace 55f2234b on 523d4287)
ffn/work/trace: ready.sh (build, dry, replay), check.sh, run.sh NAME WAY (coordinator only), sheet.py (--old = difference to an older trace; unknown kernels are refused; rows from the trace, 64 or 128), lists/WAY.txt. The new sheet gives decode3's page of trace64a byte for byte.
Floor of today's latents (values_v2) was not known to the old sheet (sums missing); trace64a did not use that kernel. For 128 rows: merge plain's way, ROWS=128, add its name to run.sh, dry run for its lists.

## 2026-12-26 review of way 26 (523d4287 against 3c52a8ff), CPU only
- No wrong bit, no buffer fault found. flow.py: who last wrote what a launch reads, 90 lists (30 batches x 3 cards), 95115 readers: the same in same8, way 30 and way 26; the script catches a planted overwrite. It relies on the extents declared in the bounds file.
- GAP 1: the list checks compare with the pf:: switches, not with the way. Seven of eight switches of way 26 left off end in DRY PASS (only same5 is caught).
- GAP 2: nine kinds of launches can be missing without a message (index k, engram kv, dense gate+up, dense down, q_b, values, out, routed up, site attn). Flags of vj_hy41_pre_diag are not checked.
- GAP 3: --ends cut to 64 + N tokens, so the new latents (from position 128) never ran in a partly filled batch; split extends the test.
- Trace: sheet carries the note about fullwide, basecheck.sh refuses when way 26 has changed (it did so at f2b18e76). Merge only after split says "final".
- 16:10 trace engine merged with split's final caad8543: 3ebfff05, check.sh ALL PASS. Lists of exact64, way 30 and way 26 at 1920 tokens byte-equal to those of 523d4287, the source of bundle1920a's build (ffn/lists26/go.sh, go.log). Start: run.sh trace64b bundle.

## 2026-12-26 trace64b, ranking, preparation of trace128a
- trace64b (way 26, 64 rows, MEASURED): 2044.5 us a token at 0 to 383 (floor 832.4), 2192.5 at 1536 to 1919 (901.2). Sheet work/trace/trace64b.sheet.
- Eight products 762 us, floor 361, gap 401: uneven waves 83 (DERIVED, 240 SIMDs, 3 waves each), vector instructions beside the product 37 (counted in the machine code), waiting for reads about 122 (SIMULATED minus the arithmetic, seven products), about 160 unknown (router 43, k_b 33, values 30). Scripts gaps/. Not the cause: rounds of adding up 11 to 13 (sums64a, MEASURED), volume of the partial sums at most 10.5.
- 128 rows: floor unchanged (832.7 / 903.1), since the sums limit it, not the bytes. Uneven waves 83 -> 60.
- trace128a prepared: hy41/ffn-trace128 (19e3547f, way 31 8c01a729 + trace), engine_trace3, scripts work/trace128, check.log ALL PASS. sheet.py knows plan_mix and plan_keep; the pages of trace64a and trace64b are unchanged.
- Limit at 128 rows (trace128/limit.py, DERIVED): floors alone 868 us = 1152 tok/s; every block at the best measured share 0.67 about 1543 us = 648 tok/s.

## 2026-12-26 the unknown part of the products (work/sim160, simulator d6476e8ccf61, copy with order switch in builds/hy41/ffn/sim160/simcopy)
- 128 rows, us a token at 0 to 383, SIMULATED: table.py. Router launch 80.5 = full waves 66.3, uneven 5.4, inside the code 4.8, memory 3.9; k_b 27.4 = 13.5, 1.1, 0.7, 12.1; values 25.9 = 18.3, 2.6, 0.8, 4.3.
- Card minus simulator at 64 rows (trace64b): router 47, values 31, k_b 15. My "k_b 33 unknown" had no simulation of its memory in it.
- Router alone (diag1, 128 rows, same kernel and size as kv_a): FP32 217 to 304, Q8 kv_a 103 to 208 MEASURED; simulator 60 to 204 for both. With level 1 sets and 256-byte level 2 channels taken straight from the address: router 298 / 179 / 143 / 291 at 6 / 12 / 24 / 2 pieces (card 287 / 257 / 217 / 304), kv_a unchanged. Rows 12,288 bytes apart put all 64 lanes into one set and one channel; 12,352 bytes cure it in the simulator (75 / 62 / 77). My rule, written before the run (all eight within 15 %), was NOT met: likely, not proven. In the joined launch the simulator shows only 27 us of it (128 rows), 7 (64 rows).
- Values, routed up, q_b (heads64a, fastest times): card minus simulator grows with the number of waves up to about 700 (card full), values then stay at about 50 us a launch. Cause unknown. TLB misses as set in the model do not fit (kv_a 200 instead of 113).
- Long waves first: qa +2.7, q_b +2.9, values +3.7, routed up +1.1, out -1.6, router -1.3, k_b about +1.7: about 9 us a token slower. OUT, the paper (23 faster) is refuted.
- Way 31 KEEP: 1844.2 / 1844.5 us a token. trace128a runs on 19e3547f as built; do not touch engine_trace3 or ffn/trace128 until it has ended.

## 2026-12-26 trace128a (way 31) and the row spacing
- trace128a, MEASURED: 1764.1 / 1918.4 us a token, floor 832.5 / 903.1. Plausible: the speed run rows128all1920a gives 1764.5 / 1919.1 for the same positions; expert choices equal to trace64b in 245 of 246 batches and layers, the last (layer 41 at 1792) is not run with 64 rows (--lean).
- Router launch 397 us on the card, 258 in the simulator.
- lanes.py (lanes.log, lanes2.log, lanes3.log): sets of level 1 and channels of level 2 reached by the lines of one load, all launch kinds but the exchange. Activations lie as [32 tokens][3072 columns][32], one line holds 16 tokens, so model width is NOT their row spacing. Crowded: router weights (1 set, 1 channel, +8.5 us a token), index store (8 sets, +0.7), query norm (1 set for 8 lines, +0.1). All others 0.
- Experts: up IQ2_XXS (tiles 8, 4), up IQ2_S, down IQ3_XXS, down IQ3_S (tiles 8): 0 % crowded, one expert repeated, pattern only. The other formats and gather, expert act not simulated; row spacing 196 to 816 bytes (DERIVED: no crowding).
- Spacing 12352 and 12416 bytes are equal (joined launch 285 -> 257). Control: kv_a at 4096 instead of 3264 bytes must get slower, 75 -> 123 at 24 pieces, 61 -> 85 at 12 (SIMULATED with addresses taken straight).
- stride is an argument of vj_hy41_pre_diag; hy41_prefill_bounds.hpp line 95 fixes it to the packed row; the decoder reads the same router field (hy41_step.hpp 167), so another spacing touches loader and decoder too.

## Review of hy41/prefill-draft 26338ec0 (2026-12-26, read only)
- No fault found in the engine: every launch path holds the state check. Judge holes: nothing checks decoding after the switch back (needs gr-1000b at the end), first token not compared, end of run not looked at.
- Plants and the ref command on the stand-in: /srv/dev-bulk/builds/hy41/ffn/review-merged (plants.py, ref4.sh, ref4.log: 504 cache numbers, rc=0).
