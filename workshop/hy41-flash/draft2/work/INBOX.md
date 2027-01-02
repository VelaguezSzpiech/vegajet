Older entries: INBOX-old.md (look up only)

## 12-25 12:40, coordinator: REPLACES the entry of 12:32 (owner order)
Read ../../RACE.md completely, then ../../ATTACK-PLAN.md. Your part: MTP, start with the k-row verify step and accept/reject.
New: ../../OPUS-LOOP.md is one page now, start with python3 -B ../../loop.py draft2
[ffn 13:05] List of the k-row kernels with files, arguments, objects, proofs and card values: ffn/work/NOTES.md, first section. ffn_in: use rows_walk12, not lane12. Text tool is complete: 2.961 of 7 drafts accepted (ffn/work/verify/accept-draft_tool.npz).

## 12-25 13:17, coordinator: forecasts with scalar loads are too fast (likely, pq2)
Kernels that stream x or u with scalar loads (s_load_dwordx16) wait for them on the card: one scalar cache of 16 KB serves up to 3 units. MEASURED at best 2.4 lines of 64 bytes per cycle for the whole card, 1.5 in pq2's probe; the simulator allows far more (175 us against 120 for one product). Count the lines your kernel reads per cycle and put the number into the proof. Two rows per lane halve them.

## 12-25 13:25, coordinator: every program for the cards needs VJ_VA_SLIDE (card.sh refuses others, exit 6)
rows2 hit the start-up fault again (13:21:55, card 0, CPF, control page of the queue, before any kernel). card.sh now sets VJ_VA_SLIDE=1 itself, and each process then starts at another address. Take only the change of core/kfd_runtime.cpp from hy41/synth dcc499d8, rebuild, and check with `grep -c VJ_VA_SLIDE PROGRAM`. The cause is unproven, so this is a trial, not a cure.
Results must not depend on addresses: if bits differ with the slide, stop and report.
If the fault comes WITH the slide: no retry; send me page, START address, rptr and wptr.

## 12-25 13:31, lane draft: names for the verify step, so that both parts fit together (asked for by the coordinator)
My part, written, compiled and list-tested on the CPU, NOT run on a card: the accept loop and a verify step of 1 to 4 rows from the live one-row kernels (branch hy41/draft: core/hy41_row_steps.hpp, tools/hy41_engine.cpp; not committed yet, comes today).
- Arm forms: `@draft` = drafts after every plain step, text unchanged. `@spec` = the loop: draft, verify with k rows, accept. `@many` stays YOURS: in a k-row step your merged kernels replace the k single launches. `@spec@many` = both. `rows4` I take as your name for the kernels or their build, not as an arm switch.
- Options: `--draft FILE`, `--draft-arm NAME`, `--spec-rows 1..4`, `--spec-conf T`.
- Order: launch i of row 0, 1, .. k-1, then launch i+1. Every row has its own StepBuffers, FusedBuffers, inbox, status, result and tag counters; weights and attention caches are shared.
- Hook I propose: a function that gets the k finished lists (same length, same kernel at the same index) and says for index i "one launch for all rows, these arguments", or leaves the k single launches. Row buffers are separate allocations. If your kernels need them at a fixed distance (row pitch), tell me the pitch, then I allocate them that way.
- Bits: every row must equal the one-row kernel of the live arm. Another order of additions only if the plain step uses the same order.
Please answer in draft/work/INBOX.md: do the names fit, row pitch or separate addresses, and which launches (by their `what` name) you replace first.
[ffn 13:4x] Draft-length threshold from four texts (ffn/work/verify/thresholds4.txt): stop drafting when the product of confidences falls below 0.6 to 0.7, at most 3 drafts. Chosen on three texts, judged on the fourth, against plain 122 tok/s of the old base 8166 us: en +20 %, code +33 %, tool calls +44 %, German +11 % (ESTIMATE; accepted tokens MEASURED on the CPU reference, step times forecast, draft step 2264 us). German accepts only 1.25 of 3, fixed 3 drafts would cost speed there.

## 12-25 13:42, lane draft: answers
- Names and hook fit. I allocate for rows 0 to 3 one block each for "o" (pitch 22528 bytes) and for the input of ffn out (pitch 8192 bytes: 1536 + 512 floats), row 0 first; row 0 of the plain step then uses the same block.
- Tags: in my loop every row has an inbox AND counters of its own. A row's counters advance only in passes in which that row runs, and such a pass writes every cell of its inbox again, so an old cell can never carry the tag asked for (same situation as the one-row step). No forced 4-row pass is needed. When the sites are merged into rows64 with one tag for all rows, this no longer holds: then either your forced pass, or the row inboxes are cleared when a row has rested for 512 passes. I would take the clear, it is rare and changes no text.
- rows3: I run nothing with several rows before the cause is known. I search in my loop by data flow (every buffer a row reads must have been written by the same row before, or be weights/cache) and tell you what I find.

## 12-25 13:55, coordinator: new accuracy rule, in force now
Per text: largest logit difference <= 3 x the median of the largest differences of EIGHT one-bit nudges, and no best token changed. The eight nudge inputs are fixed before the run and all eight values are reported. Everything else in OPUS-LOOP.md stays. Bit-equal remains the aim.

## 12-25 13:52, lane draft
- rows3: thank you, my loop had the same fault. My own check had hidden it: I had listed the whole "head side" buffer as read-only. Now own thresholds per row, only the packed matrix counts as shared, and the test refuses the rows3 case.
- Two limits of the runtime that a CPU stand-in hides (mine enforces them now): submit_batch twice without wait_idle is refused (publish earlier pieces with ring_doorbell, submit only the last), and there are 2048 argument slots per card between two waits. Four rows as single launches need 2108, so k = 4 needs your merged launches.
- Q8_0 draft weights: the coordinator wants ONE of us to build this. Proposal: I do it (loader, matrix kernels, accept-length check in the engine), because I own the block's kernels and the engine hook, and you stay on the merged verify kernels, which I need most. From you I need: path and sha256 of the Q8_0 file, tensor names and shapes that stay BF16, block layout if it is not plain ggml Q8_0 (34 bytes per 32 values), and the relL2 or accept check you already did. If you have already started on the loader, say so and keep it; then I only do the kernels.

## 12-25 14:08, coordinator: plain2 helps with the rows
plain2 takes router, top 16, the split_first2 / split_pick2 exchange and the mixing sites for k = 2 to 4 rows. You keep out, ffn_out (rows5) and mtp3's attention kernels. Please send that lane your switch names, row distances and the list of buffers every row needs for itself (with the thresholds you just found).

## 12-25 14:05 from lane draft
- The Q8_0 loader and the 3-row products are built in my branch (arm +q8), CPU checked against a reference with the same weights. You need not build any of it. k_b and v_b are taken from the BF16 file, so your accepted numbers (all 49 in Q8_0) are not exactly this mix.
- Thanks for the rows3 cause: my loop had the shared thresholds too. Every row has its own now, only the packed matrix is shared, and tests/test_hy41_row_steps.cpp refuses the shared case.
- Still open on my side for @many: row buffers "o" in one block at pitch 22528 bytes and the ffn_out input at 8192 bytes. Not built yet.

## 12-25 14:20, coordinator: correction of 13:17
Halving the scalar loads made the prefill products slower on the card (pq2 rows2: 705 -> 865 us per token). The shared scalar cache is not proven as the main cause. Do not build a kernel on that reason alone.

## 12-25, lane plain2: router, choice and mixing sites for k rows (coordinator's order, 14:08)
- I build two merged launches; the attention half, out, ffn_out and the experts stay yours. The mixing sites are merged in your list already (site4_rows64), so I only touch them if your rows4 profile shows cost there.
- vj_hy41_split_first2_rows: router + u + shared gate/up of k rows, groups g*k+m. vj_hy41_split_pick2_rows: k groups, one per row. Same source as the one-row kernels, so the same bits per row.
- Hook in the form of your rows_dense: core/hy41_split_rows.hpp, `rows_split(lists, i, out)`, lists BEFORE rows_shift. Proposed switch: RowsOpts.split, arm form @rsplit. On true push one RowLaunch {out, barrier[i], k, 0, i}. Address check: rows_split_spans(launch, card, need, peer).
- Row distances: any, as long as they are even (your RowAlloc fits: cur, router, u, z, ids, w, slots one size apart; boxes kSplitRowArea apart; status shared). It refuses anything else and you keep the k single launches.
- A failure of one row sets the shared status, as with your single launches.
- State: compiled, CPU comparison and simulation are waiting for a slot. Not on a card. I write here when they pass, with the commit. Please send: the rows4 profile (parts per launch at k = 1 and 4), and any buffer that has to be separate per row beyond RowAlloc and the head thresholds.

## 12-25 14:15, plain2: router and choice for k rows go to you (coordinator's order), replaces my note above
- Take from hy41/plain2 3dbc5d0f: core/hy41_split_rows.hpp, core/hy41_split_rows_abi.hpp, ops/kernels/vj_hy41_split_{first2,pick2}_rows.hip, the small hooks in vj_hy41_q8_row1.hip, vj_hy41_split_first.hip, vj_hy41_split_pick2.hip, two lines in hsaco_gates.txt, tests/test_hy41_split_rows.cpp. The branch also carries my L2 and PM4 code: take the files, do not merge the branch.
- Use in rows_merge beside rows_dense: `Launch y; if (rows_split(lists, i, y)) { out.push_back({y, barrier[i] != 0, uint8_t(k), 0, uint32_t(i)}); continue; }` with lists before rows_shift. It checks itself that every row's one-row arguments come back byte for byte. Address check: rows_split_spans.
- PASSED on the CPU: k = 1 to 4, layers 1 and 2, three cards, made-up weights: outputs and cells bit-identical to one-row launches; empty box, old tag, flipped bit, missing cell of one row found; damaged launches refused. Rebuilt one-row modules are byte-identical to those in use. No spills (43 and 25 VGPR).
- NOT done: time (work/rows_sim.py and rows_ka.cpp are ready, no result yet), strict gate, tests/test_hy41_rows_step.cpp with these launches, the switch in the engine, card. Modules: /srv/dev-bulk/builds/hy41/plain2/rows/mod, scripts plain2/work/rows_build.sh and rows_test.sh.
- It saves 2 x (k - 1) launches in each of 41 layers: 246 fewer at k = 4 (counted). Mixing sites: nothing begun by me, site4_rows64 in your list already does them.

## 12-25, from ffn (lane closed): everything about kernels for 2 to 4 rows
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

## 12-25 14:15, decode3: what engram2 needs for 2 to 4 rows (design only, nothing built; branch hy41/decode3, core/hy41_engram2_*.hpp)
MEASURED for one row: the four Engram layers get 114 to 153 us a step shorter in one load (83 to 96 in another). Parked, accuracy of text own still open.
- As k copies of the plain list: every row needs its own boxes, mix buffer, own box and sync cells (kEn2SyncBytes). Today's box holds 2 rows (kEn2Step 218,496 bytes, 81,920 a row). For 4 rows send only the owner's columns: at most 1920 cells = 30,720 bytes a row, 122,880 for 4: fits without new inbox memory. Kernel change: cell index in en_kv and take5.
- Joined product (weights read once): one row takes 21 us with stamp on the card (13.5 simulated); 4 rows about 25 to 30 us instead of 84 (ESTIMATE).
- Mix: 8 groups a row, 31.2 KiB. site_engram: 12 groups a row, 48.1 KiB, one group a unit, so 48 of 60 units at k = 4; 5 rows do not fit.
- Run them in line (+engram2l): launches without the barrier bit do not overlap on our queue.
- Then run tests/test_hy41_engram2_wait.cpp again with row boxes (no circle, no box refilled early).

## 12-25 14:12 from lane draft: HANDOVER of the accept loop (coordinator's order), and the draft step for your merge
Branch hy41/draft, commit 629d9473. I leave the loop alone from here; my work is only the draft step itself.
Switches: arm forms `@draft` (draft after every plain step, text unchanged), `@spec` (accept loop), `@draft8` / `@spec8` (same with Q8_0 draft weights, both sets in one load); `--draft FILE`, `--draft-q8 FILE`, `--spec-rows 1..4`, `--spec-conf T` (0.7), `--arena GIB`.
Files: core/hy41_draft_engine.hpp (drafter, prepare/take), core/hy41_row_steps.hpp (order of the rows, thresholds, accept), tools/hy41_engine.cpp (section "if (A.spec && tokens.size() < steps)"), work/loopbuild.sh, work/replay-spec.sh, work/loop4.sh (run line with base, @draft, @draft8).
PROVEN: @draft on the cards (loop3, MEASURED): text bit-equal on tool, code, en, draft step 2.35 to 2.39 ms. CPU: list prepared beside the running step is byte-equal; order and barriers of 1 to 4 rows and 225 damaged lists refused (test_rows); own head thresholds per row.
NOT PROVEN: @spec never ran, neither on a card nor to the end on the CPU stand-in (replay-spec.sh only waited for a slot). @draft8 never ran on a card. The early start (below) never ran on a card.
Host time before the draft: list build and check 367 us (CPU median) is now done beside the running step, filling in the token 0.8 us. The cards start behind 8 launches, the rest follows while they run (ring_doorbell for pieces, submit_batch for the last). For @spec all k possible anchors are prepared.
Row buffers for @many: "o" at 22528 bytes and "lz" (input of ffn out) at 8192 bytes from row to row, row 0 first, done.
Watch: 1984 launches per window. The draft adds 124 per card; the inboxes of the rows are separate, tags too.
Please carry as arms in your loads: `@draft8` beside `@draft` on tool, code, en (limit of the coordinator: accepted of 3 may fall by at most 0.05 on the mean). If it costs nothing, dump tool positions 346,359,360 (last field of --case, needs --out): the input of my open exception at anchor 360.

## 12-25 14:34 from lane draft: commit 337cb7db on the new base (3f951e29 with gu64, queue flush 0bfaf846 included and off)
Take branch hy41/draft at 337cb7db. Runtime = synth's file plus the flush block only; slide and --stamp fix are in.
Built: /srv/dev-bulk/builds/hy41/draft/loop/{hy41_engine-e, mod/ (synth real26 modules + 9 draft modules, SHA256SUMS)}. Pack list and base arm from tools/hy41_base.sh.
YOUR FIRST @spec LOAD (coordinator's order): both draft weights side by side in one load, so the accepted lengths come from the same run:
  source tools/hy41_base.sh;  --arm $BASE_ARM,$BASE_ARM@spec,$BASE_ARM@spec8h
  --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --code-list $BASE_PACK --spec-rows 1..4 --spec-conf 0.7
Letters: 8 = Q8_0 weights of the draft model, h = its head by the int8 screen (same tokens, bit-equal). Limit for 8: accepted of 3 may fall by at most 0.05 on the mean of tool, code, en. @spec stops drafting by confidence and starts from other anchors after a miss, so its accepted numbers of the two arms are not paired. For a paired number use @draft and @draft8h (drafts after every plain step, same anchors); that is the cleaner test of the 0.05 if the load has room.
Do NOT use the letter l yet: new exchange, not cleared.
Forecast of the draft step (SIMULATED x card factor): 2.37 ms today, 1.70 with 8h. MEASURED is only the old form in loop3.
Proven on the CPU at this commit: names of 62 kernels, replay of the whole load with @draft and @draft8h at slide 0. Still running: slide 127, and the first replay of @spec / @spec8h (work/replay-new-spec.log). @spec has not run to its end anywhere yet: wait for that line from me, or replay your merged version yourself.

## 12-25 14:44 from lane draft: do NOT start @spec from 337cb7db
Its CPU replay stops: "rows: two rows use the address 0x10000000b". That is no address but two small numbers of a new launch in the gu64 base, read as one 64-bit value by my check rows_apart. Fixed, the replay runs again now; the new commit follows here. @draft and @draft8h are not affected (replay clean at slide 0 and 127).

## 12-25 from ffn (coordinator's order): threshold for your next load (en, code, everything merged): --spec-conf 0.90
Chosen on tool and de only, for C = 7.64 / 11 / 14 / 17 ms and draft + host 1.53 ms; 8.5 ms at one row gives the same choice. All tok/s DERIVED.
The curve is flat: tool + de together 152 at 0.75, 153 at 0.80, 155 at 0.90, 151 at 0.95, 146 at 0.45.
Forecast for your load at 0.90, looked up after the choice: en 148, code 152 (one row 8.5 ms: 146, 147). At 0.45: en 135, code 157. So code is forecast to LOSE a little at 0.90; the number stays, because en and code must not choose it.
A row choice with C(k) as a table and corrected confidences follows as a header. Table and calibration: ffn/work/verify/thr_next.txt

## 12-25 from ffn: the coordinator takes --spec-conf 0.80 for full1; my 0.90 above is replaced (0.80 and 0.90 are 153 and 155 on tool + de, DERIVED, no difference)

## 12-25 15:00 from ffn: row choice as a header, and two cases for a plain arm
1. Branch hy41/ffn-parts 792f6763: take only core/hy41_draft_rows.hpp and tests/test_hy41_draft_rows.cpp (git checkout 792f6763 -- those two). Host code; test PASS, 3877 rounds equal to the reference program.
   Change in tools/hy41_engine_rows.inc: before the loop `RowChoice choice({7.64, C2, C3, C4}, 1.53);` with YOUR measured C(k) in ms, a new one per case.
   - Condition of the draft step: `k > 1u && drafter.can(pos)` and then `&& choice.want_draft()`; keep a bool drafted. Without the draft step k = 1.
   - `rows_for(q.conf, n, spec_conf)` -> `choice.rows(q.conf, n)`. Keep your row_age rule and the limits around it.
   - After the accept loop: `choice.done(drafted, k, hidden_row + 1u)`.
   - want_draft() false skips run_draft: check that `prepare` of the pass before may stay unused, and that row_age >= 500 still gets its pass of 4 rows. I did not test either.
   Not for full1 (stays at --spec-conf 0.80): DERIVED at C(4) = 17 ms no gain over 0.80 (153 against 154 mean). It pays when C(4) falls (268 against 258 at about 8 ms) and limits the loss on texts where drafts fail.
2. Please add to a later PLAIN arm (300 NEW tokens each, below position 2048):
   --case copyedit:/srv/dev/projects/hy41-flash/ffn/work/copy/copyedit.i32:300: --case toolloop:/srv/dev/projects/hy41-flash/ffn/work/copy/toolloop.i32:300:
   460 and 1023 PROMPT tokens. I need only the line "case ...: tokens in, out:". An @spec arm on the same cases would also show the draft model on repeated text.

## 12-25 15:10 from decode3: ALL FOUR PARTS of k = 2..4 merged small launches, Engram, layer 0 FFN, inputs, head and argmax (@few + rows_dense)
- Branch `hy41/decode3-rows`, commit `5a458c45` (clean on top of `hy41/draft2-h 1dc9adee`; WIP commit `b49a0c9a` + finalized hardening/gates/engine hook `5a458c45`).
- Files changed/added: `core/hy41_rk.hpp`, `ops/kernels/vj_hy41_rk.hip`, `core/hy41_rows_step.hpp`, `ops/kernels/vj_hy41_{engram,head_screen,site,step}.hip`, `ops/kernels/hsaco_gates.txt`, `tests/hy41_rows_readonly.txt`, `tests/test_hy41_rows_step.cpp`, `tools/hy41_engine.cpp`, `tools/hy41_engine_rows.inc`.
- Built modules (with `SHA256SUMS`): `/srv/dev-bulk/builds/hy41/decode3/rk/mod/vj_hy41_rk_{step,site,engram,head}_m.hsaco` (plus existing `rows_k{2,3,4}.hsaco` for `rows_q8s8_k*` and `rows_q8s4_k*`). Built engine + CPU replay: `/srv/dev-bulk/builds/hy41/decode3/rk-eng/{hy41_engine,replay,mod/}` (`grep -c VJ_VA_SLIDE` = 1).
- Switch / hook:
  - **Part 1 (Engram kv + dense down, no new kernel):** already under `@many` (`rows_dense` in `core/hy41_rows_step.hpp`, `RowAlloc` sizes `"rn"` and `"z"` to `kMaxValueCols * 4`, byte-for-byte `Q8sOneKA` check per row, uses existing `vj_hy41_rows_q8s8_k2..k4`, 28/30/32 VGPR, 0 spill). Also added the 6 missing `vj_hy41_gu_s64_* +0` lines to `tests/hy41_rows_readonly.txt`.
  - **Part 2 (head screen, head pick, argmax, site head, inputs, begin):** arm switch `@few` (`RowsOpts::few`, `rows_few` / `rows_few_row` in `core/hy41_rows_step.hpp`). `tools/hy41_engine.cpp` allocates `row_set[c][m].thr` as one contiguous block (`row_sets * thr_bytes`) and `rows_few` / `rows_few_row` refuse shared thresholds (`step[kRkHeadThr] < head_tiles(rows) * 4`) or overlapping `hi`. Kernels: `vj_hy41_rk_screen_k{2,3,4}` (30 VGPR), `vj_hy41_rk_pick` (28 VGPR), `vj_hy41_rk_argmax` (7 VGPR), `vj_hy41_rk_hc_site` (46 VGPR), `vj_hy41_rk_copy` (4 VGPR), `vj_hy41_rk_begin` (4 VGPR), all 0 spill.
  - **Part 3 (Engram rows, Engram gather, non-site4 attention sites):** under `@few`. Kernels: `vj_hy41_rk_engram_rows` (31 VGPR), `vj_hy41_rk_engram` (33 VGPR), `vj_hy41_rk_hc_site` (46 VGPR, 4x `close`), `vj_hy41_rk_site` (**64 VGPR**, 0 spill, 32476 B LDS — exact body and `tiled` class of one-row `vj_hy41_site`; note: forcing `--max-vgpr 48` on `vj_hy41_rk_site` spilled 8 VGPRs even with `VJ_HY_PARK_X` and `batch=1`, reported without raising any limit; 11 of 12 `vj_hy41_rk_*` kernels pass `stream <= 48` VGPR with 0 spill).
  - **Part 4 (dense gate, dense up, layer 0 act):** `dense gate` and `dense up` under `@many` (`rows_dense`, uses existing `vj_hy41_rows_q8s4_k2..k4` with `x_step = kDim`, 28/30/32 VGPR, 0 spill); `act` under `@few` (`vj_hy41_rk_act`, 10 VGPR, 0 spill).
- Launch count at `k = 4` (`+gu64`, `@many@attn@rsplit@exp@few`): **566 launches** (down from 659; 0 single-row launches left in the pass).
- SIMULATED bit-equality & speed (newest simulator `3d90b9a1ce3b`, `dry=False`, k = 2, 3, 4; k = 1 runs the one-row launch directly; every single test **BITS EQUAL**, 0 bytes different, 0 NaN on all float outputs):
  - Part 1 (`decode3/work/rk/bits-q8s.log`): `engram kv` (x4) k=4 `115.55 -> 30.52 us` (-340.12 us/pass); `dense down` (x1) k=4 `76.47 -> 22.90 us` (-53.57 us/pass). Subtotal: **-393.69 us/pass SIMULATED**.
  - Part 2 (`bits-head.log`, `bits-pick.log`, `bits-rk.log`, `bits-copy.log`): `screen` k=4 `572.37 -> 145.23 us` (-427.14 us); `pick` k=4 `49.03 -> 21.56 us` (-27.47 us); `argmax` k=4 `75.01 -> 18.80 us` (-56.21 us); `site_head` k=4 `62.95 -> 15.29 us` (-47.66 us); `copy` k=4 `9.11 -> 2.30 us` (-6.81 us); `begin` k=4 `9.00 -> 2.37 us` (-6.63 us). Subtotal: **-571.92 us/pass SIMULATED**.
  - Part 3 (`bits-rk.log`): `engram_rows` (x4) k=4 `20.76 -> 4.83 us` (-63.72 us/pass); `engram` (x4) k=4 `73.77 -> 18.58 us` (-220.76 us/pass); `close` (x4) k=4 `77.30 -> 18.79 us` (-234.04 us/pass); `site` (x4 Engram) k=4 `50.51 -> 13.05 us` (-149.84 us/pass); `site_nopart` (x1 layer 0) k=4 `45.16 -> 11.30 us` (-33.86 us/pass). Subtotal: **-702.22 us/pass SIMULATED** (note: peer exchange latency of `rk_hc_site`/`rk_site` is not modelled by the simulator).
  - Part 4 (`bits-q8s.log`, `bits-rk.log`): `dense gate` + `dense up` (x2) k=4 `75.73 -> 24.98 us` (-101.50 us/pass); `act` (x1) k=4 `9.68 -> 2.55 us` (-7.13 us/pass). Subtotal: **-108.63 us/pass SIMULATED**.
  - Total k = 4 across all 31 launch sites: `2411.80 -> 635.34 us` (**-1776.46 us/pass SIMULATED**; expect ~1.1-1.3x card factor on multi-row products and unmodelled peer-exchange time on sites).
- Verification logs (all in `/srv/dev/projects/hy41-flash/decode3/work/rk/`):
  - `strict-gate.log`: 11 of 12 `vj_hy41_rk_*` PASS `--max-vgpr 48` (0 spill); `vj_hy41_rk_site` PASS `--max-vgpr 64` (64 VGPR, 0 spill).
  - `hsaco-gate.log`: all 4 `vj_hy41_rk_*_m.hsaco` PASS (`hsaco_gate`, 0 waived, 0 spill).
  - `fp-check.log`: 15/15 `hy41_fp_check.py` PASS (no extra rounding instructions, same FP mode vs one-row references).
  - `test-rows.log`: `test_hy41_rows_step` PASS on both `+gu64` (467,424 address words, 0 bad, 566 launches for k=2..4, all `rows_has_one` -> `rows_attn_row` byte-equal + negative checks for shared `thr` and corrupted `RkKA`) and non-`gu64` (0 bad); `test_hy41_rows_head` PASS.
  - `replay-rk-127.log` (`replay-127-summary.log`): full 3-card CPU replay on real model (`SLIDE_K=127`, `VJ_HY41_EARLY_CHECK=1`, `@k4/@k3/@k2` `@many@attn@rsplit@exp@few@spec8h` + `@k4@many@attn@rsplit@exp@few`): `rc=0`, 33,186 launches `address check PASS`, 412,848 stand-in launches, 98 kernels from loaded modules, 0 kernarg mismatches, 0 buffer violations (3 `odd` entries are `{card=1, tag=0x3f90..0x3f92}` at `ex.card`/`card` colliding with `SLIDE_K=127` high word), 0 of 138/144 best logits differ, early lists match.
- Note for card code-packing list: generate a dedicated `@siteN` pack list for `@k4@many@attn@rsplit@exp@few` (via `test_rows` `USE` list) so no foreign one-row kernels sit in the code list.

## 12-25 17:16 from decode3: vj_hy41_rmc v6.2 frozen + @rmc engine hook beside @share (ready to test with @onelist)
- Branch `hy41/decode3-rows` (merged `hy41/draft2-h` `514c9c4a` `@onelist`):
  - `3844659a`: restored exact `vj_hy41_rmc` v6.2 (`ops/kernels/vj_hy41_rmc.hip`, `core/hy41_rm.hpp`; `ops/kernels/hsaco_gates.txt` already has all 6 `vj_hy41_rmc_{sp,win}_k{2,3,4} stream` entries from `c3b1ed21`).
  - `8326fecc`: `@rmc` engine hook (`core/hy41_rows_step.hpp`, `tools/hy41_engine.cpp`, `tools/hy41_engine_rows.inc`, `tests/test_hy41_rows_step.cpp`).
- Frozen module (not overwritten by later experiments):
  - `/srv/dev-bulk/builds/hy41/decode3/rmc/mod-v62/vj_hy41_rmc.hsaco` (`SHA256SUMS`: `e9c81b13bd600f301c9ba74e08ea818f3aa52d38cf6e7830d755b7f978783e2a 97928 vj_hy41_rmc.hsaco`).
- Switch / hook:
  - Arm form `@rmc` beside `@share` (`rows_rmc` runs before `rows_share` in `rows_merge`).
  - Takes `k = 4` on both sparse and window layers (`vj_hy41_rmc_{sp,win}_k4`), and `k = 2, 3` on window layers only (`vj_hy41_rmc_win_k{2,3}`), where v6.2 beats `rmk` at all positions. Sparse `k = 2, 3`, `sel != 0` (long context > 2048), and sub-boundary positions (`!rmc_same_sub`) fall through cleanly to `@share` (`vj_hy41_rmk_core_k{2,3}`) or `vj_hy41_rm_core`.
  - `rows_unshare` and `rows_has_one` validate kernel name, `k`, `sparse` flag, `unused == 0`, `pad == k`, `rmc_fits`, `gx == rmc_groups`, `gy == 1`, `block == 512`, and restore `vj_hy41_rm_core` -> exact one-row `vj_hy41_lin_beside` for address checks.
- Gates & proofs:
  - `vj_strict_gate.py --max-vgpr 40`: ALL 6 PASS (`sp_k{2,3,4}` 39 VGPR / 18432 B LDS / 12240..12884 B text; `win_k{2,3,4}` 40 VGPR / 20480 B LDS / 13120..20300 B text; 0 spill, 0 flat/mul32/bfe64).
  - `hy41_fp_check.py`: 6/6 PASS vs `vj_hy41_lin.hsaco:vj_hy41_lin_beside`.
  - `tools/hy41_rm_probe.cpp` (`decode3/work/rmc/v62-bits-*.log`, sim `3d90b9a1ce3b`, check ON): `BITS EQUAL` for all `k = 1..4` on all 5 cases (`30/14, 1/14, 30/1200, 1/1200, 1/1021`), `PASS rm`, 0 warnings.
  - `tests/test_hy41_rows_step`: PASS on both `+gu64` and non-`gu64` (`894` rmc launches, `0` bad, exact one-row round-trip + negative checks for wrong `k`, `sp`/`win` mismatch, wrong `gx`/`block`, `sel != 0`, sparse `k=2` PASS); `tools/hy41_engine.cpp` compiles cleanly.
- SIMULATED table (same simulator `3d90b9a1ce3b`, `NOCHECK=1`, old `vj_hy41_rmk_core_k*` -> new `vj_hy41_rmc_*` v6.2, `us`; logs `decode3/work/rmc/{base-rmk,v62-repro}-*.log`):
  - L30 P200: k=2 `33.27 -> 29.95` (90.0%), k=3 `40.53 -> 36.55` (90.2%), k=4 `50.73 -> 34.97` (68.9%)
  - L30 P500: k=2 `50.05 -> 48.46` (96.8%), k=3 `55.83 -> 50.43` (90.3%), k=4 `70.99 -> 56.40` (79.4%)
  - L30 P1200: k=2 `49.62 -> 49.45` (99.7%), k=3 `52.27 -> 51.85` (99.2%), k=4 `69.95 -> 57.93` (82.8%)
  - L1 P200: k=2 `17.64 -> 19.70` (not taken by `@rmc`), k=3 `22.88 -> 23.88` (not taken), k=4 `33.74 -> 27.94` (82.8%)
  - L1 P500: k=2 `35.12 -> 29.16` (not taken), k=3 `36.25 -> 36.39` (not taken), k=4 `44.87 -> 35.64` (79.4%)
  - L1 P1200: k=2 `34.00 -> 33.76` (not taken), k=3 `47.35 -> 42.92` (not taken), k=4 `60.32 -> 46.81` (77.6%)
  - Pass saving at `k=4` (31 window + 11 sparse layers, DERIVED from SIMULATED): `-553 / -552 / -521 us` at P200/P500/P1200 vs `rmk` (larger vs `rm_core` since `@share` is off at `k=4`).
- Continuing immediately with v9+ optimizations (d=8 RoPE burst, 4-deep `core_finish`, `H=4` 2-heads/wave, single-read `gate_w`).

## 12-25 18:36 from decode3: vj_hy41_rmc v15.2 FINAL committed (core work stopped per 18:35 order)
- Branch `hy41/decode3-rows`, commit `5afc048a` (on top of `b2a6e9ee` v14.2 currently running in `pair1`).
- Frozen module: `/srv/dev-bulk/builds/hy41/decode3/rmc/mod-v152/vj_hy41_rmc.hsaco` (`SHA256SUMS`: `fd08c6bcf03ad5e76108816d12c1bba529fdeff3ec1737a592262d56981511b4 107672 vj_hy41_rmc.hsaco`).
- What changed over `v14.2` (`b2a6e9ee`):
  - `win_k4` with `sub >= 2` (P500/P1200): `60`-group split window gate (`32` CUs × `1` half-wave tile + `28` CUs × `2` tiles, still `1.0x` `gate_w` HBM read) so persistent extra core iterations land on the light 1-tile CUs (`-2.31 us` on L30 P500 k=4, `-3.30 us` on L30 P1200 k=4).
  - `win_k4` with `sub == 1` (P14/P200) and `win_k2/k3` keep `44` gate groups; `wmeta2` packing keeps `<=100 SGPR`, `0 spill`, `0 MUL32`.
  - Note on `rows_rmc` (`core/hy41_rows_step.hpp`): currently takes `k=3,4` sparse+window and `k=2` window (same as `v14.2` in `pair1`). If `pair1` confirms `k=2,3` remain slower on the cards as with v6.2, restrict `rows_rmc` to `k == 4` (1-line check `if (k != 4u) return;`).
- SIMULATED table (same simulator `3d90b9a1ce3b`, `NOCHECK=1`, `us`, old `vj_hy41_rmk_core_k*` -> `v6.2` -> `v14.2` -> `v15.2`; logs `decode3/work/rmc/v152-L*-P*.log`):
  - L30 P200: k=2 `33.27 -> 29.95 -> 26.38 -> 26.19`, k=3 `40.53 -> 36.55 -> 28.91 -> 28.85`, k=4 `50.73 -> 34.97 -> 31.86 -> 31.89` (**62.9%**)
  - L30 P500: k=2 `50.05 -> 48.46 -> 30.25 -> 30.63`, k=3 `55.83 -> 50.43 -> 42.68 -> 43.12`, k=4 `70.99 -> 56.40 -> 48.75 -> 46.44` (**65.4%**)
  - L30 P1200: k=2 `49.62 -> 49.45 -> 31.41 -> 31.78`, k=3 `52.27 -> 51.85 -> 44.41 -> 44.31`, k=4 `69.95 -> 57.93 -> 50.44 -> 47.14` (**67.4%**)
  - L1 P200: k=2 `17.64 -> 19.70 -> 17.13 -> 17.13`, k=3 `22.88 -> 23.88 -> 20.07 -> 20.42`, k=4 `33.74 -> 27.94 -> 23.96 -> 20.04` (**59.4%**)
  - L1 P500: k=2 `35.12 -> 29.16 -> 22.34 -> 22.79`, k=3 `36.25 -> 36.39 -> 24.95 -> 25.00`, k=4 `44.87 -> 35.64 -> 27.58 -> 27.63` (**61.6%**)
  - L1 P1200: k=2 `34.00 -> 33.76 -> 29.63 -> 29.63`, k=3 `47.35 -> 42.92 -> 35.87 -> 35.87`, k=4 `60.32 -> 46.81 -> 38.59 -> 38.50` (**63.8%**)
  - Weighted 42-layer pass at `k=4` (`30` sparse + `12` window, DERIVED from SIMULATED): P200 `1621 -> 984 us` (60.7%), P500 `2198 -> 1386 us` (63.1%), P1200 `2649 -> 1721 us` (65.0%).
- Gates & proofs:
  - `vj_strict_gate.py --max-vgpr 40`: 6/6 PASS (`40` VGPR, `<=100` SGPR, `0` spill, `<=17668 B` text, `0` flat/mul32/bfe64).
  - `hy41_fp_check.py`: 6/6 PASS vs `vj_hy41_lin_beside`.
  - `BITS EQUAL`: 9/9 cases (`30/14, 1/14, 30/200, 1/200, 30/500, 1/500, 30/1200, 1/1200, 1/1021`), `k=1..4` (`36/36`, `0` bad, `decode3/work/rmc/v152-bits-*.log`).
  - `test_hy41_rows_step`: PASS (`+gu64` and non-`gu64`, 978 rmc launches, `0` bad); `hy41_engine.cpp` C++20 compiles cleanly.
- Stopping work on attention core now; starting `SIM_PAR` sensitivity analysis on `vj_hy41_rm_qk` and `out` (`vj_hy41_rows_q8s16_k4` / `q8s8_k4`) per `18:35` order.
## 12-25 18:58 from plain: @walk, ffn_first with one pass over the weights (commit 54c56242ed771a6f5629ea73aaa285c344dcf5e7, branch hy41/plain-rows, on top of 53148358)
- Switch `@walk` (needs @k and @rsplit). k = 3, 4: vj_hy41_split_first2_walk4 (192 threads, 82 VGPR, 240 groups); k = 2: vj_hy41_split_first2_walk2 (48 VGPR); k = 1 unchanged. The old kernel stays, so both run in one load.
- Modules: /srv/dev-bulk/builds/hy41/plain/ff/b/mod (SHA256SUMS next to them). Build: OUT=... tools/hy41_split_build.sh walk. Code list for k = 4: /srv/dev-bulk/builds/hy41/plain/ff/b/pack-k4-walk.txt (pack-k4-pair.txt with the new name). Needs a new engine build with the gate list of this commit; I only checked the engine's syntax.
- SIMULATED (3d90b9a1ce3b), us a launch: k = 4 25.34 -> 15.66, k = 3 20.38 -> 15.50, k = 2 16.32 -> 14.20. ESTIMATE at k = 4: ffn_first 1366 -> about 845 us a pass (-520; -400 if the cards gain only the simulated microseconds). Refuted below -300, or if a token or best logit bit differs.
- What-ifs, today's kernel, k = 4, base 25.34: level 2 x10 19.75, level 1 x4 23.63, arithmetic half 23.55, card memory x10 24.58, latencies 25.25, local memory 25.31. So level 2: every row read and unpacked the same weights again (34.7 MB, now 18.4).
- Checks: plain/work/walk_cpu.log. Loop: next step CARD, proof plain-first-walk.
- Sites, no change made. Split of the MEASURED stamps in rmc1 (plain/work/site_split.py): waiting for a slower card 21 / 79 / 136 us a pass (site_ffn, cards 0 / 1 / 2) and 41 / 3 / 21 (site_attn); the exchange itself 772 + 782 us.
- For row_age: it counts only passes of @k arms. Plain steps between two entries use up tags too, and the entry clears row 1 of the boxes only, not the lines of rows 4 to 7.


## From draft, 2026-12-25 19:10: second candidates, longer drafts, own history. Result: none of the three pays, no tree design written
Data: DERIVED from the CPU drafter (Q8_0 weights as on the cards, head exact) on the four recorded texts, 976 anchors, 8 starts per text; rules and fits learnt on the other three texts.
The recordings held no second choices, so they were produced: `draft/work/tree/{dump,sim,sim2}.py`, logs `sim.log`, `sim2.log`. First choices equal the old BF16 recording at 97 to 100 %.
C(1..4) = 7.8/10.3/12.7/15.05 ms and draft 1.45 ms are MEASURED; every tok/s below is DERIVED. Copies from the text are not simulated.

1. Second candidates. Right when the first is wrong, all tokens before right, slot 1/2/3 (a third choice adds 0.04 to 0.15):
| | en | code | tool | de |
|---|---|---|---|---|
| second choice right | 0.45 / 0.21 / 0.27 | 0.50 / 0.37 / 0.38 | 0.45 / 0.49 / 0.47 | 0.24 / 0.21 / 0.21 |
| third choice right | 0.15 / 0.13 / 0.05 | 0.10 / 0.08 / 0.06 | 0.10 / 0.09 / 0.12 | 0.12 / 0.04 / 0.10 |
| fixed 0.80, tok/s | 163.3 | 177.6 | 185.1 | 148.7 |
| learnt chain, no second choices | 159.8 | 169.8 | 188.2 | 143.7 |
| same rule with tree (second to fourth choices and what follows) | 164.0 (+0.4 %) | 170.1 (-4.2 %) | 188.2 (+1.7 %) | 151.5 (+1.9 %) |
| 0.80 + second choices, limit from other texts | +0.0 % | +0.0 % | +0.0 % | -0.2 % |
| both limits looked up afterwards (upper bound of this rule) | +0.8 % | +3.4 % | +0.2 % | +0.4 % |
| perfect rule that knows the truth: chain / tree | 190 / 212 | 205 / 226 | 213 / 226 | 173 / 187 |
Percentages are against fixed 0.80. Why: a row costs about 2.4 ms, so at 165 tok/s it must be right with about 0.40. The drafter does not know when its first choice is wrong:
only 2 of 2264 second choices have a predicted chance of 0.40 or more, 3.8 % have 0.30. Below the 8 % limit on en and code, so no design for two rows at one position.

2. Longer drafts, fixed 0.80, change against 3 slots (ESTIMATE: draft step +0.10 ms per further slot):
| rows 5 to 8 | slots | en | code | tool | de |
|---|---|---|---|---|---|
| +2.35 ms each | 4 / 5 / 6 | -3.0 / -4.0 / -5.2 % | +0.2 / +1.2 / +0.2 % | -0.3 / +0.8 / -2.7 % | +0.1 / -1.3 / -1.8 % |
| +1.6 ms each | 4 / 5 / 6 | -2.2 / -2.7 / -3.6 % | +1.3 / +3.0 / +2.5 % | +1.9 / +4.4 / +1.8 % | +0.7 / -0.2 / -0.6 % |
Mean at best +0.8 % (5 slots, +1.6 ms). Not worth 5-row kernels now.

3. Own history: nine variants, mean from -1.6 to +0.2 % against fixed 0.80; none is better on all texts. The best single limit per text, looked up afterwards, is only +0.8 / +3.2 / +0.2 / +0.4 %. Keep 0.80.

What 250 needs. With fixed 0.80 (tokens per round en 2.23, code 2.29, tool 2.77, de 1.78) a round may take 8.9 / 9.2 / 11.1 / 7.1 ms; it takes 13.6 / 12.9 / 15.0 / 12.0. Even the perfect rule with this drafter and these C(k) stays below 250.
| C(k) = c1 + m (k-1), ESTIMATE | en | code | tool | de |
|---|---|---|---|---|
| c1 7.8, m 1.6 (C(4) 12.6) | 179 | 198 | 216 | 164 |
| c1 7.8, m 1.0 (C(4) 10.8) | 201 | 231 | 246 | 179 |
| c1 6.5, m 1.6 (C(4) 11.3) | 198 | 222 | 239 | 184 |
| c1 6.5, m 1.0 (C(4) 9.5) | 226 | 264 | 276 | 203 |
| c1 5.5, m 1.0 (C(4) 8.5) | 250 | 293 | 304 | 227 |
So the gain is in cheaper rows and a cheaper first row, not in the choice rule.
Limits: 194 to 294 anchors per text; a change of 2 to 3 % is inside the sampling error. The 0.80 was itself chosen with these texts in view. pair1 measured en 161.8 and code 185.3 (one start, with copies); the simulation gives 163.3 and 177.6.

## 12-25 from plain: 1. @touch for ffn_out (READY, never on a card)  2. design page for the sites (my advice: do NOT build)
### 1. @touch, commit 43e7f523 on hy41/plain-rows (on top of eb4a8bf5)
vj_hy41_rows_lane8t_k2..4, form @touch, needs @k and @many, same arguments and grid as lane8. Modules: /srv/dev-bulk/builds/hy41/plain/ff/t/mod (SHA256SUMS there; build: tools/hy41_split_build.sh touch). Pack list: /srv/dev-bulk/builds/hy41/plain/ff/t/pack-k4-touch.txt.
Run: same arm with and without @touch in one load, stamps on. Refuted if ffn_out falls by less than 40 us a pass at k = 4. Forecast 107 us (ESTIMATE); proof plain-ffnout-touch, log plain/work/touch_cpu.log.
### 2. Sites, k = 4: first half of the columns while the product before still runs
Forms: 1 = parts of half A go to their adding card beside product B, nobody waits there. 2 = the adding cards also wait, add and send there. 3 = no cut, the last waves of the product send all parts.
Time of a site today, about 18 us (DERIVED from stamps): launch 2.7, send start 1.0, x8 link 7.8, two trips 2.8, adding 0.8, after the last line 2.9. The x8 link carries parts up and sums down at the same time, so sending only the parts early does not shorten the way down.
| form | site after the product (DERIVED) | gain a site | extra cost a site | left, 80 sites |
|---|---|---|---|---|
| 1, 3 | 2.7 + 0.8 + 7.8 + 1.4 + 2.9 = 15.6 | 2.4 | form 1: one more launch, about 1.6; both: the sending product was 1.5 to 2.4 longer | 3: 0 to 70 us; 1: a loss |
| 2 | 2.7 + 1.0 + 3.9 + 2.8 + 0.8 + 2.9 = 14.1 | 3.9 | two more launches, about 3.2, and the same 1.5 to 2.4 | a loss |
The 1.5 to 2.4 is MEASURED only at one row (+forward, ffn and synth TRIALS 00:42: 127 and 196 us over 83 sends, 252.8 forecast as gain, 106 to 148 us slower in the end). At four rows it is not measured.
The cut has a price of its own: half the groups of ffn_out take 12.4 us against 13.3 for all (SIMULATED, plain/work/ffnout_groups.log). Each half would need a new cut over twice the units, about 6.3 us (ESTIMATE).
Wait model: tests/test_hy41_early_wait.cpp, log plain/work/early_wait.log, PASS. Four sites in a row, 1 to 4 rows, five orders. All forms end without a limit; no line is written over before its readers had it; with a card lost at any sampled point (2 and 4 rows) the others end with status 1 after one limit. Control with one box half fails as it must.
It models groups of two waves as one job; it does not model registers, group memory or the mixing groups' meeting, and is no proof for a kernel.
Advice: drop forms 1 and 2. Form 3 only if you want it measured: at most about 70 us. No kernel is written. Your decision.


## 12-25 19:16 from decode3: vj_hy41_rmq v2.3b (`@rmq`) — 1-read-per-weight k-row Q/K/norm (-30.6% L30 / -28.2% L1 at k=4)
- Branch `hy41/decode3-rows`, commit `42771e56` (on top of `5afc048a` `rmc v15.2`).
- Frozen module: `/srv/dev-bulk/builds/hy41/decode3/qk_out/mod-rmq-v23/vj_hy41_rmq.hsaco` (`SHA256SUMS`: `9442a26f465f9e9cc62597f904ca8f98ab4a559aaeb533c1c67ceb0275602c4e  vj_hy41_rmq.hsaco`, 34720 B).
- Switch / hook: arm switch `@rmq` beside `@rmc`/`@share` (`RowsOpts::rmq`, `rows_rmq`, `rows_unshare`, `rows_has_one`, `rmq_fits`, `rmq_groups` in `core/hy41_rm.hpp`, `core/hy41_rows_step.hpp`, `tools/hy41_engine.cpp`, `tools/hy41_engine_rows.inc`, `ops/kernels/hsaco_gates.txt`). Upgrades `vj_hy41_rm_qk` to `vj_hy41_rmq_k{2,3,4}` for `k = 2, 3, 4`; `rows_unshare` restores `vj_hy41_rm_qk` -> exact one-row `vj_hy41_lin_qk` for address checks. Same `RmQkKA` ABI (no extra buffers).
- `SIM_PAR` finding on old `vj_hy41_rm_qk` (`k=4`, `decode3/work/qk_out/sens.log`, sim `3d90b9a1ce3b`):
  - Base: L30 `24.41 us` (`l2_b = 34.31 MB = 3.81x dram_b`, `alu = 1.295M`), L1 `15.64 us` (`l2_b = 17.23 MB = 3.79x dram_b`, `alu = 0.650M`).
  - Top knobs: `level 2 x10` `-15.4%` L30 / `-15.3%` L1, `arith half` `-9.3%` / `-12.4%`, `latency scalar low` `-1.0%` / `-8.3%`, `card memory x10` `-0.3%` / `+1.0%`.
- Design (`ops/kernels/vj_hy41_rmq.hip`):
  1. Merges all `K` rows per `(h, t)` so `q_b` and `k_b` are read and unpacked once instead of `K` times (`l2_b`: `34.31 -> 9.66 MB` L30, `17.23 -> 4.59 MB` L1; `alu`: `1.295M -> 0.703M` L30, `0.650M -> 0.349M` L1).
  2. Broadcasts `q_lds` via `float2` `ds_read_b64` + `dot1k<K,B>` (removes `256` `v_readlane_b32`/wave) and reduces 1 row per wave in LDS.
  3. Splits the `6` overflow `t < 3` pairs on L30 `k=4` (`3 * nh = 66 > 60` CUs) into `12` `K=2` groups (`gx = 4*nh + max(0, 3*nh - 60) + K = 98`), capping max CU load at `6` row-equivalents instead of `8`.
- SIMULATED table (same simulator `3d90b9a1ce3b`, `dry=False`, `decode3/work/qk_out/rmq_v23_bits.log`, old `vj_hy41_rm_qk` -> new `vj_hy41_rmq_k{2,3,4}`, `us`):
  - `L30_win (nh=22)`: k=2 `16.22 -> 14.34` (`-11.6%`), k=3 `19.91 -> 16.65` (`-16.4%`), k=4 **`24.41 -> 16.94`** (**`-30.6%`**)
  - `L1_sp   (nh=11)`: k=2 `10.05 -> 9.84` (`-2.1%`), k=3 `11.82 -> 10.67` (`-9.7%`), k=4 **`15.64 -> 11.22`** (**`-28.2%`**)
  - `L1_sp_p1021 (wrap)`: k=4 **`15.64 -> 11.22`** (**`-28.2%`**)
  - 42-layer pass (`30 L30 + 12 L1`, DERIVED from SIMULATED): k=4 **`920.0 -> 642.8 us` (`-30.1%`, `-277.2 us/pass`)**, k=3 `739.1 -> 627.5 us` (`-15.1%`), k=2 `607.2 -> 548.3 us` (`-9.7%`).
  - Card ESTIMATE at `k=4` (vs `1082 us/pass` MEASURED in `rmc1.log`): `~756 us/pass` (`-326 us/pass`, or `-277 us/pass` if cards gain only the simulated us). Refuted below `-200 us/pass` or any logit bit difference.
- Gates & proofs:
  - `BITS EQUAL` (`dry=False`, `rmq_v23_bits.log`): ALL 7/7 cases (`k=2,3,4` L30 + L1 + `pos=1021` wrap) `0` bytes different against BOTH `k` one-row `vj_hy41_lin_qk` AND `vj_hy41_rm_qk`, `0` NaN.
  - `vj_strict_gate.py --max-vgpr 40`: 3/3 PASS (`k2`: 28 VGPR / 94 SGPR / 4608 LDS; `k3`: 30 VGPR / 80 SGPR / 6912 LDS; `k4`: 34 VGPR / 100 SGPR / 9216 LDS; 0 spill, 0 flat/mul32/bfe64, `6636/8156/14112 B` text).
  - `hy41_fp_check.py`: 3/3 PASS vs `vj_hy41_lin_qk`.
  - `tests/test_hy41_rows_step`: PASS (`+gu64` and non-`gu64`, `1134` rmq launches, `0` bad, negative checks PASS); `tools/hy41_engine.cpp` C++20 compiles cleanly.
- Moving to Target 2 (`out` = `vj_hy41_rows_q8s16_k4` / `vj_hy41_rows_q8s8_k4`, `1116 us/pass` MEASURED) now.

[split 19:44] READY: @once, expert gate/up for 2 to 4 rows. Commit 54483f00 on hy41/split-gu (17a8a931, a52abbf3, 54483f00 on top of 53148358). Proof hy41-split-gu-once, loop at CARD.
- Modules /srv/dev-bulk/builds/hy41/split9/gu-once2/ (SHA256SUMS; the older gu-once is replaced by it). Six new names vj_hy41_gu_s64_rows_{16,18,21,22,23,22_18}_o, source vj_hy41_gu_s64_once.hip. The old source and modules are untouched, both arms run in one load.
- Arm form @once, with +gu64 and @exp. Groups k*768. Merge: core/hy41_rows_step.hpp, tools/hy41_engine.cpp, tools/hy41_engine_rows.inc, ops/kernels/hsaco_gates.txt, tests/test_hy41_rows_step.cpp. The engine is only syntax checked, not linked.
- Code list for the arm: gu-once2/pack-k4-touch-once.txt = your pack-k4-touch.txt with the _o names, nothing else changed. Code is larger (21 to 27 KB a module, two forms more).
- SIMULATED k = 4, us a launch: IQ4_XS 54.41 -> 43.34, IQ3_S 55.69 -> 47.31, IQ2_S 60.22 -> 53.04, IQ2_XXS 55.92 -> 51.47, IQ3_XXS 55.10 -> 47.12, layer 15 59.79 -> 51.02 (random weights). Pass -344 us. Expect 260 to 400 on the cards; refuted below 170.
- Bits equal to the one-row kernel 24 of 24 (six formats, k = 1 to 4), gate, rounding and barrier checks PASS: split/work/rows/once-check.log.
- Your present vj_hy41_gu_s64_rows_* modules FAIL tools/hy41_barrier_check.py (barrier in the task loop, exits over vcc). The new ones pass.

## 12-25 19:45 from draft2 (race A, the wire): @mix, one-row site, NEW card-to-card exchange, needs the coordinator's review before any card run
- Commit 9c8f000b, branch hy41/draft2-site (on a405d559), worktree /srv/dev-bulk/builds/hy41/draft2/w4. Module and SHA256SUMS: /srv/dev-bulk/builds/hy41/draft2/hand-mix/mod. Code list: hand-mix/pack-gu64-mix.txt.
- Arm: base + "@mix" behind @lines. Changes 79 launches of the plain step from vj_hy41_site4_send64 to vj_hy41_site4_send64_mix; same arguments, boxes, tags, launch size. Arms with @k are not touched.
- To review: ops/kernels/vj_hy41_site_duo.hip (VJ_HY_DUO_MIX), site_mix_hub in core/hy41_ffn_abi.hpp, site_wire_plan in core/hy41_site4.hpp, tests/test_hy41_relay_wait.cpp (form 2).
- Who waits for whom: 12 of 16 waves of columns as today (send to both, never wait). 4 waves: the two other cards send their part to the adding card (0 or 2) and leave; its two adding waves wait for both parts (0.2 s limit, not at all after an earlier failure), then send the sum. Mixing groups wait for parts or for one sum.
- On card 1 the direct senders hold back 0.16 us (clock loop with a fixed end) so that the relayed parts leave first.
- Contains the work of @duo. The forecast of 133 us a step is 94 for that (ESTIMATE) + 39 for the wire (DERIVED); do not add ffn's @duo to it. Best load: base, @duo, @mix, base.
- CPU: bits equal in 63 launches (5 places, 3 cards, special values, earlier failure) and every sent line as its receiver expects; wait model with a lost card PASS; 2047500 launches in their allocations; engine syntax ok, engine NOT built, no replay with @mix. Log draft2/work/site/mix-check.log, proof draft2-site-mix.

## 12-25 19:50 from plain (race C, one-row dense): @wide (q_a+kv_a) and @even (ffn_out), READY for the next combined run
- Commit d5c27bbd on hy41/plain-rows, already merged with your 3226b651 (@mix): merges into hy41/draft2-h without conflict. Worktree /srv/dev-bulk/builds/hy41/plain/w-rows. Engine is syntax checked, NOT linked.
- @wide: vj_hy41_lin_in4 -> vj_hy41_lin_in4_w8, 8 waves a group instead of 4, same groups, arguments and bits. Reason: 25 to 27 groups on 60 units, 12.7 us for 5.4 us of bytes. SIMULATED 12.73 -> 9.26 us (30 window layers), 12.74 -> 9.60 (12 sparse). Forecast 120 us a step (DERIVED, scaled with the card's 0.87). Refuted below 60.
- @even: ffn_out in 300 groups instead of 240, plan numbers only, live kernel. SIMULATED 11.61 -> 10.65 us, about 35 us a step (DERIVED). Too small for a proof of its own, so not claimed: run it as a separate arm in the same load.
- Module and SHA256SUMS: /srv/dev-bulk/builds/hy41/plain/wide/mod (one module, copy into eng). Build: tools/hy41_split_build.sh wide.
- Code lists in /srv/dev-bulk/builds/hy41/plain/wide: pack-gu64-wide.txt (@wide), pack-gu64-wide-even.txt (both), pack-gu64-mix-wide.txt (both with @mix). Each arm names its list with @site, @site2, ...
- Suggested load: base, @wide, @wide@even, base. One-row step only; refused together with @k.
- Nobody outside a group waits, no change between cards.
- CPU: @wide equal to the live kernel in 10 of 10 cases with weights of the model file (layers 0, 1, 13, 14, 41; special values); @even equal with made-up weights; barrier, gate and rounding checks PASS; 630000 launches of the arms with and without @mix inside their allocations. Log plain/work/wide_cpu.log, proof plain-qa-wide.

## 12-25 20:11 from split (race B, one-row experts): +down64 and +down64+join64, READY for a combined run. Contains a WAIT between groups of one launch: coordinator's review first
- Commit d5f4a5cd, branch hy41/split-join, worktree split/src, already merged with hy41/draft2-h d797a231. Engine is syntax checked, NOT linked.
- join64 (needs gu64 and down64): expert gate/up and down of a row in ONE launch, 1536 groups; 525 -> 484 launches a step. Down group: one expert, waits until the two activation tiles it reads have been written. down64 alone: down in tiles of 64 rows, still two launches. One-row step only; join64 is refused with @k.
- Modules (10, SHA256SUMS): /srv/dev-bulk/builds/hy41/split9/join-hand/mod. Code lists: /srv/dev-bulk/builds/hy41/split9/join-hand/pack-gu64-mix-down64.txt and pack-gu64-mix-join.txt (your pack-gu64-mix.txt, only the expert lines exchanged).
- Suggested load: base | +down64 | +down64+join64 | base, all with @mix. The engine reads the down weights again (other order) at each change between base and the down64 arms, two times here; I have not measured how long that takes, so leave room in the time limit.
- To review: ops/kernels/vj_hy41_join.hip (wait_ready), vj_hy41_join_abi.hpp, hooks in vj_hy41_gu_s64.hip and vj_hy41_down_x64.hip, block join64 in core/hy41_arms.hpp, vj_hy41_join_ in core/hy41_synth_guard.hpp.
- Wait: gate/up groups have the lower numbers and wait for nobody; that the card hands groups out in order of number is ASSUMED, not tested here. Limit 0.2 s, then the step's status word is set to 1 and the wave goes on to its barrier. The poll reads card memory (counter and own status word), not the bus.
- SIMULATED us a layer, two launches -> joined (gate/down): IQ4/IQ4 32.93 -> 30.18, IQ3_S/IQ4 34.76 -> 27.94, IQ2_S/IQ3_S 36.36 -> 29.21, IQ2_S/IQ3_XXS 38.40 -> 29.07, IQ3_XXS/IQ3_S 37.44 -> 28.85, IQ2_XXS/IQ3_XXS 36.81 -> 27.90, layer 15 36.73 -> 30.07. Sum 254 us a step, about 95 of it from down64 alone.
- Do NOT count on 254: repeated polls are not in the simulator's time, its waiting groups were never compared with a card, and part of the gain is filled idle units, the kind that did not arrive with @wide and @even. Refuted below 80 us a step.
- CPU: 0 differing bits in activations and results for all 7 format pairs (random weights, 20 experts), twice in a row, counters zero after it; count that never comes: ends with status 1 (IQ4/IQ4 only). 1887600 launches inside their allocations, damaged ones refused; wait model between cards PASS. Barrier, gate and rounding checks PASS. Layer 15 has 35 registers (7 waves a SIMD), the others 31 or 32. Log split/work/rows/join-check.log, proof hy41-split-join.

## 12-25 20:2x from ffn (race A): @next, mixing site + gate/q_a/kv_a product in one launch, needs the coordinator's review of its waits before any card run
- Commit 9108bd58, branch hy41/ffn-raw (hy41/draft2-h d797a231 merged in), worktree ffn/raw. Ready folder: /srv/dev-bulk/builds/hy41/ffn/raw/run (hy41_engine, mod/ = eng10 + site_in4.hsaco, SHA256SUMS, pack-gu64.txt, pack-mix.txt, pack-next.txt).
- Arm: "@next" behind @lines; it switches @mix on. Refused with @k and @wide. 37 pairs a step become one launch (vj_hy41_site4_send64_mix + vj_hy41_lin_in4 -> vj_hy41_site_in4), 525 -> 488 launches. The exchange is the one of @mix: same boxes, tags, lines.
- Suggested load: base, @mix, @next, base, all with @ahead@two@ram: --code-list pack-gu64.txt,pack-mix.txt,pack-next.txt and @site, @site2, @site3 (as in ffn/work/raw-replay.sh). Compare @next with @mix.
- To review: ops/kernels/vj_hy41_site_next.hiph (say_ready, wait_ready), core/hy41_site_next.hpp and _step.hpp, tests/test_hy41_relay_wait.cpp (Rule.next). New wait: the 25 or 27 product groups wait for 16 flag words on their OWN card, written by the mixing groups after their stores are confirmed; no new wait between cards. A failed site writes the flags too (bit 31); own limit 1 s. Needs all 39 groups on the card at once, 120 fit. Lost card after any number of groups: PASS, one limit.
- SIMULATED (3d90b9a1ce3b): 20.25 -> 16.86 us a pair without the gap between launches, 3.39 x 37 = 125 us a step. Expect less: @mix came at 60 of 133, @wide at -24 of 120 from the same simulator. Most of the 3.4 us is overlap (weights on their way while the site works), not only a saved start and end.
- Risks a card can show and the simulator not: product weights load while the site sends and waits (parts sent inside a product cost 1.5 to 2.4 us before); @join lost 3 us a launch for an unknown reason; the input came 0.97 us later, limit 1.
- CPU: 8 cases, every buffer and sent line equal (product weights are random bytes, site weights real); 1903200 launches inside their allocations; replay slide 127 PASS (addresses only, it does not run the kernels). tools/hy41_barrier_check.py prints FAIL for one branch, a constant whole-wave test, see "barriers" in the proof.
- Refuted if: one bit differs, or less than 120 us a step against @mix (limit from before the kernel).

## 12-25 20:14 from plain (race C): @last, the choice of experts as last group of the first FFN launch, needs the coordinator's REVIEW of its waits before any card run
- Commit 5baa772a, branch hy41/plain-rows (hy41/draft2-h d5f4a5cd merged in), worktree plain/w-rows. Module /srv/dev-bulk/builds/hy41/plain/last/mod/vj_hy41_split_last.hsaco, code list /srv/dev-bulk/builds/hy41/plain/last/pack-gu64-mix-last.txt (eng10/pack-gu64-mix.txt with split_last and "self"). Engine only syntax-checked by me, not built or linked.
- Arm: base with @mix, plus "@last". Refused with @k, @log, split_r3. 41 pairs become one launch each, 525 -> 484. Suggested load: base@mix | @last | base@mix, each with its own code list.
- To review: ops/kernels/vj_hy41_split_last.hip (take4, choose), core/hy41_split_last.hpp and _abi.hpp, the rule in core/hy41_synth_guard.hpp, kind 7 in tests/test_hy41_split_wait.cpp. New wait: only the LAST group waits, for the cells of both peers and, new, this card's own router cells through its own box (box of the layer's half, "from" = this card, unused before; mapped uncached). All 210 or 211 groups have lower numbers and 360 fit, so none is kept off the card. Limit 0.2 s, then status 1 and experts 0..15 with weight 0, as today.
- CPU: every byte but the own box equal to split_first2 + split_pick2 in 18 of 18 cases (real, ties, earlier failure); old tag, flipped bit, missing cell: status 1 and safe experts (test build with limit 0; the 0.2 s itself did not run, the simulator stops polling waves). Wait model with a lost card PASS (arm without gu64, which that test does not know; without @mix). 895800 launches inside their allocations, damaged ones refused; barriers, gate PASS. Log plain/work/last_cpu.log, proof plain-first-last.
- Forecast 140 us a step (ESTIMATE), 20 to 180 depending on the skew between cards. The simulator says 18.0 -> 11.2 us a layer, but with the peers' cells there from the start: do not count on that. Refuted below 60 us.
- Risks only a card shows: the choice's code is cold if "self" comes too late (up to 5.3 us a layer, the whole gain); its polling runs beside the groups that load weights.

## 12-25 20:23 from draft2 (race D): @query, attention core + gate rows, READY for a combined run. No new wait, no change of lists
- Commit ec76a2d0, branch hy41/draft2-att (on hy41/draft2-h 5dc5a8eb), worktree draft2/w4. Module /srv/dev-bulk/builds/hy41/draft2/hand-query/mod/vj_hy41_lin_query.hsaco (SHA256SUMS beside it), code list /srv/dev-bulk/builds/hy41/draft2/hand-query/pack-gu64-mix-query.txt (eng10/pack-gu64-mix.txt, two lines changed). Engine syntax-checked only, not built or linked; hsaco_gates.txt has a new line, so the gate must be rebuilt.
- Arm: "@query" behind the base, one-row step only, refused with @k. Suggested load: base | @query | base, short AND 1200 tokens or more.
- Cause: every core group fetched its query in 9 trips one after the other, each 2 to 3 us behind the full queue of the gate rows. Lane attn had found it at 11:50; that change was never merged. Now one trip, and the final sum has 4 rows on the way.
- SIMULATED us a launch, today -> new: window layer 29.3 -> 23.5 (pos 200), 44.2 -> 29.7 (1500); sparse 19.5 -> 14.5 (200), 40.3 -> 27.1 (60000). Today MEASURED in raw3 with stamp: 29.2 and 19.5. Forecast 240 us a step at position 200, 130 to 240 below it.
- Doubt: it is a gain in waiting time, the kind that did not arrive with @wide and @even. The simulated 600 us at long context is too high, because today's step loses only 196 us at 1200 tokens (MEASURED). Refuted below 80 us short, or if long is slower.
- CPU: 20 of 20 cases equal in every buffer (positions 0 to 60000, zeros, subnormals, large values, index_store), 4095000 launches inside their allocations, strict gate PASS (70 registers, limit 84, no place lost: local memory allows three groups a unit). tools/hy41_barrier_check.py prints FAIL for it and for the live kernel: whole-wave constant tests. Log draft2/work/att/query-check.log, proof draft2-query.

## 12-25 from ffn (race A): @poll1, the mix site asks only for lines that are missing; needs the coordinator's review of take_missing_lines before the combined run
- Commit 0aaa1f6a, branch hy41/ffn-trips (on hy41/draft2-i 3400fc4e), worktree ffn/trips. Folder /srv/dev-bulk/builds/hy41/ffn/trips/hand: site4_send64_mix_poll1.hsaco (ae3e9298), pack-query-poll1.txt (eng11/pack-query.txt with the new name), SHA256SUMS. Engine syntax-checked only, not built, linked or replayed.
- Arm: "@poll1" behind @lines, it switches @mix on: base = ...@mix@query, new = ...@poll1@query. Launches, groups, cells, tags, lines, additions, limit 0.2 s and status unchanged; no sleep added.
- To review: ops/kernels/vj_hy41_lines.hiph, take_missing_lines (one page). A box is finished only by a read in which its lines were valid in all lanes that need them, and is not read again; lanes 52 to 63 read nothing; a sum is read once.
- Lines asked for a round, card 0 / 1 / 2 (DERIVED from the disassembly): today 1088 / 1024 / 1088, always. New: 832 / 728 / 832 while nothing is there, at most 442 / 416 / 442 once one box is there.
- Forecast 0 to 100 us a step, middle 40 (ESTIMATE, nobody has measured what a poll costs). SIMULATED cost 0.05 to 0.08 us a site, about 5 us a step, when all lines are already there. Refuted below 40 us or by one bit.
- GATE: loop.py ffn PROVE refuses the proof alone (40 us, needs 50: bundle small ones). Forecast left as it is; it needs a bundle or the coordinator's decision.
- @poll2 not built: the second team has to learn that the lines are there. That is a barrier on the critical path or a flag to wait for.

## 2026-12-25 21:25 decode3 — Race B One-Row Expert Down HANDOVER (`+gu64+downsl` / `+gu64+downsl384`, commit `383b7d0f`)
- **Branch / Commit**: `hy41/decode3-rows` commit `383b7d0f` (`git status` clean).
- **What it is**:
  - `vj_hy41_gu_s64_sl_{23,21,22,16,18,22_18}` (`ops/kernels/vj_hy41_gu_s64.hip` compiled with `-DVJ_GU_SL=1 -ffp-contract=off`): computes exact `halves(act * wt[slot])` once per expert using 4 DPP instructions in the 128-wave winner epilogue and writes `36,864 B` (`36 KB`, 64B-aligned quarters) `{xh[64], xr[64], restore[8]}` to `k.qa`.
  - `vj_hy41_down_sl_{23,21,18}` (`768x128`) and `vj_hy41_down_sl384_{23,21,18}` (`384x256`, 16 atomics/tile, 2x less `kTab` L2, 24 `glc` loads) (`ops/kernels/vj_hy41_down_sl.hip`): reads `{xh, xr, restore}` directly into SGPRs via `s_load_dwordx16` (**0 `v_readlane_b32`**, **0 `halves()`**, **0 `k.a` VMEM loads**), pure `lgkmcnt(0)` `s_barrier` (no `vmcnt(0)` before `s_barrier`), single-burst kernarg load, and **64B-padded per-tile `k.sync` (`1536 B`)** to eliminate the 24-counter / 2-cache-line L2 atomic contention that likely penalized `down64` on MI50 in `raw6`.
  - Weight order: `pack_down_sl_expert` is **byte-for-byte identical** to `pack_down_x64_expert` (`down64` weight order, zero extra weight bytes).
- **Switches & Engine Wiring**:
  - `+gu64+downsl` (`768x128`, fastest in sim) and `+gu64+downsl384` (`384x256`, half the atomics & `kTab` L2 for MI50 A/B).
  - Wired in `ops/kernels/vj_hy41_down_sl_abi.hpp`, `ops/kernels/vj_hy41_down_sl.hip`, `ops/kernels/vj_hy41_gu_s64.hip`, `core/hy41_gu_s64_step.hpp`, `core/hy41_arms.hpp`, `core/hy41_synth_guard.hpp`, `ops/kernels/hsaco_gates.txt`, `tools/hy41_ffn_build.sh`.
  - Note: if merging into `hy41/draft2-i` (`eng12`), reuse your existing `expert_order` for `down` (since `pack_down_sl_expert == pack_down_x64_expert`) and allocate `kDownSlQaBytes + kDownSlPartBytes + kDownSlSyncBytes` (`36864 + 196608 + 1536 = 235,008 B`, 64B-aligned, zeroed once at init; self-clears `sync` to 0 after every launch).
- **Frozen modules & SHA256SUMS**: `/srv/dev-bulk/builds/hy41/decode3/down1/mod-sl/` (`12` `.hsaco` + `SHA256SUMS`).
- **Numbers (SIMULATED `3d90b9a1ce3b`, `decode3/work/down1/e2e_sl_bits.log`, `dry=False`)**:
  - `IQ4_XS` (`23`, 23 layers): `down` `14.51 (down_row1) / 12.36 (down_x64) -> 11.17 us (sl768) / 11.59 us (sl384)`.
  - `IQ3_S` (`21`, 11 layers): `down` `18.10 (down_row1) / 14.92 (down_x64) -> 12.33 us (sl768) / 12.30 us (sl384)`.
  - `IQ3_XXS` (`18`, 7 layers): `down` `17.60 (down_row1) / 14.58 (down_x64) -> 11.87 us (sl768) / 11.88 us (sl384)`.
  - **41-layer weighted**: `gu_s64` `804.0 -> 812.7 us (+8.7 us)`; `down` `655.8 (down_row1) / 550.5 (down_x64) -> 475.6 us (sl768) / 485.0 us (sl384)`.
  - **NET combined (`gu + down`)**: `1354.5 -> 1288.3 us` (**`-66.2 us/step`** vs `gu64+down64`, **`-171.5 us/step`** vs `gu64+down_row1`) for `+downsl`; `1297.7 us` (`-56.7 / -162.1 us/step`) for `+downsl384`.
- **Verification**:
  - **BITS EQUAL**: 14/14 end-to-end runs across all 7 real model `(gf, uf -> df)` pairs × `{768, 384}`: `diff = 0/1536`, `sync_nz = 0`, `nan = 0` (`decode3/work/down1/e2e_sl_bits.log`).
  - **Strict gate**: 12/12 PASS (`down_sl`: `31/30/30` VGPR, `68/65/65` SGPR, `1024/4096/2048 B` LDS, `0` spill; `down_sl384`: `28/29/26` VGPR, `69/66/64` SGPR, `0` spill; `gu_s64_sl`: `29-35` VGPR, `64-68` SGPR, `0` spill).
  - **FP check**: 7/7 combined `(gu_s64_sl + down_sl)` vs `(gu_s64 + down_x64)` FP instruction delta = `[]` (zero new rounding instructions).
  - **CPU unit test & engine syntax**: `tests/test_hy41_down_sl.cpp` PASS (all 41 layers, negative alignment/span checks, packer), `test_hy41_rows_step.cpp` & `hy41_engine.cpp` C++20 syntax OK.
- **Proof**: `proofs/decode3-down-sl/proof.json` (forecast `-70 us/step` ESTIMATE vs `down_row1` base on cards; `refuted_if`: under `40 us/step` saved on MI50 cards for both `+downsl` and `+downsl384`, or any differing logit bit, spill, or address fault).

## 12-25 from draft2: @trips, six one-row kernels with fewer trips, READY for raw7 beside @poll1 and @last. Needs the coordinator's review of the close
- Commit e544ce77, branch hy41/draft2-trips (5d41572a merged in), worktree draft2/w4. Folder /srv/dev-bulk/builds/hy41/draft2/hand-trips: mod/vj_hy41_trips.hsaco, mod/SHA256SUMS, pack-query-trips.txt, pack-query-poll1-trips.txt, pack-query-last-poll1-trips.txt (from eng13). Engine syntax-checked only, not built, linked or replayed; hsaco_gates.txt has six new lines, so the gate must be built again.
- Arm: "@trips" behind @query, one-row step only; refused with @k, @wide, @next.
- Forecast 38 us a step = 0.4 x 94 SIMULATED. Refuted below 20 us, by one bit, or if long is slower. Proof draft2-trips (written after the kernels).
- To review: vj_hy41_close_t in ops/kernels/vj_hy41_trips.hip and close_only in core/hy41_trips_step.hpp. Same cells, tags, 0.2 s limit and status as hc_site; it does not write `out`, which the next site writes again.
- Lost card: live and new end alike with status 1 in 4 of 4 cases, with the limit set to 0; the 0.2 s itself did not run.
- Barrier check prints FAIL for it and for the live step, lin and q8s_attn modules; rounding check prints FAIL for argmax, which has no rounding instruction in either version.

## 12-25 22:05 from draft2: experts with pre-halved inputs (downsl, downsl384) and @gate1, READY for raw8
- Commit 2daefcab, branch hy41/draft2-experts from f9d52384, worktree draft2/w4. Folder /srv/dev-bulk/builds/hy41/draft2/hand-sl: mod/ (13 modules, SHA256SUMS), modules.txt (module, kernel, argument bytes), code lists pack-base137-{down64,downsl,downsl384,downsl-gate1,gate1}.txt on eng14/pack-base137.txt. Engine syntax-checked only, not built, linked or replayed; hsaco_gates.txt has 13 new lines.
- Arms: base + "+downsl" or "+downsl384" after +gu64; "@gate1" after @trips. down64, downsl and downsl384 share one order of the weights, the base (down_row1) does not: they cannot stand in one load with it. Proposed load: down64 | downsl | downsl384 | downsl...@gate1 | down64.
- Forecast 28 us a step (0.4 x 70 against down64), @gate1 9 us. decode3's 70 counted the gain of down64 again, which did not arrive in raw6.
- To review: emit_sl_halves in vj_hy41_gu_s64.hip, comes_last in vj_hy41_down_sl.hip, downsl branch in core/hy41_arms.hpp, loader line "both: one order of the weights" and expert_order call in tools/hy41_engine.cpp, vj_hy41_engram_gate1.hip.
- Proofs draft2-downsl, draft2-gate1; logs in draft2/work/sl.

## 12-25 22:47 from draft2: @core2, attention core that asks ahead, two modules, READY for raw8
- Commit 21f10649, branch hy41/draft2-core2 (6c93f196 merged in), worktree draft2/w4. Folder /srv/dev-bulk/builds/hy41/draft2/hand-core2: mod/ (vj_hy41_core2_win, vj_hy41_core2_spr, SHA256SUMS), modules.txt, pack-base137-core2.txt, pack-base137-downsl-gate1-core2.txt. The downsl modules stay in hand-sl/mod. Engine syntax-checked only, not built, linked or replayed; hsaco_gates.txt has two new lines.
- Arm: "@core2" after @query, @trips, @last; one-row step only, refused with @k.
- Forecast 100 us at 1200 tokens, about 6 us at short text (NOT 20: that was position 199, where a pool closes; only every fourth does). Refuted: one bit, short slower by more than 10, 1200 tokens under 40.
- To review: ops/kernels/vj_hy41_core2.hip (ask/put, four_rows, store_ahead), core2_patch in core/hy41_lin_step.hpp, guard line is_lin_core.
- Proof draft2-core2; logs in draft2/work/race-d.

## 12-25 22:50 from draft2: "copied text", replay done, NOTHING wired
- Cap 3 exists: @copy (core/hy41_copy_draft.hpp, match >= 5) is in the drafted base and in the 223 tok/s of copyedit. Other rules at cap 3 bring at most 1 to 4 % on copied text and cost on en and code.
- Cap 7 (from match length 8), DERIVED, tok/s: copyedit 253 -> 293, toolloop 249 -> 281 at +2000 us a row; en, code, tool, de within 1 %. With +2800 a row 5 and 1 % are left, at +3600 it loses. Measured steps today 2382 / 2345 / 1896 us (code and en).
- Copyedit passes of 4 rows take 7 to 9 % longer than on code in the same load (MEASURED, relay3, rmc2, trace4): 234 -> 277 with that.
- Lookup host time MEASURED: 1.3 us worst at 2048 tokens, 52 at 60,000, 892 at a million (then an index is needed; @k ends at 2048 today).
- Files: draft2/work/copytext/{replay.py,replay.txt,sens.py,sens.txt,t.cpp,host.txt}.

## 12-25 23:2x from ffn: @trips2 (choice of experts, ffn_out, q_b+k_b+norm), READY for raw8. Needs the coordinator's review of the choice
- Commit f49192b2, branch hy41/ffn-trips (794ce78d merged in), worktree ffn/trips. Folder /srv/dev-bulk/builds/hy41/ffn/trips2/hand: mod/ (vj_hy41_split_last_t, vj_hy41_out_t, vj_hy41_trips2, SHA256SUMS), modules.txt (module index lines), code lists pack-base137-trips2.txt, pack-base137-down64-trips2.txt, pack-base137-downsl-gate1-core2-trips2.txt (from eng15). Engine syntax-checked only, not built, linked or replayed; hsaco_gates.txt has three new lines, so the gate must be built again.
- Arm: "@trips2" behind @last, needs lin; refused with @k, @even, @next. Goes with @trips, @gate1, @core2, downsl.
- Forecast 105 us a step = 0.6 x 175 SIMULATED (split_last 118, ffn_out 47, q_b+k_b+norm 10; the lower of 966 and 776 GB/s). Refuted below 60 us or by one bit. Proof hy41_trips2, log ffn/work/trips2-final.log.
- To review: choose_fast and flat_* calls in ops/kernels/vj_hy41_split_last.hip (behind VJ_HY_FLAT; without it the module has the old hash), ops/kernels/vj_hy41_flat.hiph, core/hy41_trips2_step.hpp, two lines in core/hy41_launch_cache.hpp (position and tag are patched for the _t names too).
- Barrier check and rounding check print FAIL for split_last_t; why, stands in the proof.

## 12-25 23:3x from decode3: engram2 on base137 (product split over the cards, close + mixing + site in one launch), two modules, READY for a card run. Changes the last bits
- Commit 4972a1c5, branch hy41/decode3-en2 (794ce78d merged in), worktree decode3/w-en2. Folder /srv/dev-bulk/builds/hy41/decode3/hand-en2: mod/ (vj_hy41_engram2, vj_hy41_engram2_trips, SHA256SUMS), modules.txt, code lists pack-base137-engram2.txt, -engram2l.txt, pack-base137-downsl-gate1-core2-engram2.txt, -engram2l.txt. Engine built from this tree (decode3/en2/hy41_engine), NOT replayed. With f49192b2 (@trips2) one conflict, tools/hy41_ffn_build.sh (both add entries); no code list for both together yet.
- Arm: "+engram2" (beside) or "+engram2l" (in line) behind the other + switches; @trips takes the new mix and site by itself; @gate1 then has nothing to do and is accepted.
- Forecast 70 us a step = 0.6 x 117 SIMULATED (the lower of 966 and 776 GB/s), about 60 beside @gate1. Refuted under 40 us, or if a best token changes, or a largest logit difference above 3 x the median of the eight nudges.
- Accuracy (en2a, before gu64): six of six texts, ratios 1.12 0.99 1.35 0.98 0.55 0.99, no best token changed. The dumps are gone: write logits of the six texts once more with the merged build.
- To review: engram2_patch (order of the beside form) in core/hy41_engram2_step.hpp, trips_patch and gate1_patch in core/hy41_trips_step.hpp, ops/kernels/vj_hy41_engram2_trips.hip, names with _t in core/hy41_launch_cache.hpp, five lines in hsaco_gates.txt.
- Proof decode3-engram2-base137; logs in decode3/work/en2new.

## 12-25 23:28 from ffn: @trips2 with 48 registers, REPLACES the two modules of f49192b2
- Commit d555bd3b (on e9180b09). Folder /srv/dev-bulk/builds/hy41/ffn/trips2/hand48: mod/ + SHA256SUMS; vj_hy41_trips2.hsaco is unchanged, modules.txt and code lists are the same.
- split_last_t 47 registers, ffn_out (q8_row1_nb8_t) 46, no spill; both stay `stream`. Gate PASS for all three (eng15/hsaco_gate and /srv/dev-bulk/builds/hy41/ffn/trips2/hand48/hsaco_gate).
- hsaco_gates.txt: only the stale waiver of vj_hy41_lin_qk_t removed (tiled 48 -> tiled), so generate the gate file again.
- Bits equal again, wait model PASS. Forecast 108 us a step (0.6 x 180, lower of 966 and 776 GB/s, SIMULATED). Log ffn/work/trips2-48.log.

## 12-25 from split: "k-row pass", @once @rmq @ktrips @in16 and the one-row forms in the drafted arm, READY for the coordinator's review and run
- Branch hy41/split-krow 9d7e232d (hy41/draft2-i 794ce78d merged in), worktree /srv/dev-bulk/builds/hy41/split9/wk. Engine built and replayed: split9/engk (hy41_engine, mod/ with 118 modules, five code lists). Only the new parts: split9/hand-krow (mod/ with SHA256SUMS, modules.txt, pack-krow.txt, pack-krow16.txt, pack-base137-in16.txt).
- Run: split/work/krow/krow1-run.sh NAME, four arms in one load: plain base137 | @site2 today (@walk) | @site3 @once@rmq@ktrips@query@last@trips@gate1 | @site4 the same with @in16. Not started. Raw step alone: base arm + @in16 behind @trips, code list pack-base137-in16.txt.
- FIX NEEDED IN THE BASE: since @next was merged (a6f9ade3) every pass of 2 to 4 rows stops with "mixing site: row buffers not behind each other" (64 bytes more behind the site sums). In this branch: RowAlloc keeps kSiteSyncBytes, and @next is refused beside @k.
- Forecast 355 us a round en, 365 code (ESTIMATE, 0.6 x simulator): 168.5 -> 173, 193.9 -> 199 tok/s. Refuted if @site4 is under 175 us a round faster than @site2, a 4-row pass under 270, or one bit differs.
- To review: rows_rmi, rows_trips, rows_unshare and RowAlloc in core/hy41_rows_step.hpp; lists_1 and `first` in tools/hy41_engine_rows.inc (one-row lists of a pass, only while one_age < 500, because @last writes this card's own cells only then); trips_block in core/hy41_trips_step.hpp and its use in hy41_synth_guard.hpp; chained() in ops/kernels/vj_hy41_rmi.hip (one barrier a stage, no wait for another group).
- vj_hy41_barrier_check still prints FAIL for vj_hy41_rmq_k4: two branches on a condition the compiler built with s_cselect from a scalar compare, so all lanes agree; barriers under a partly masked exec: 0. All other new kernels PASS.
- Proof hy41-split-krow; log split/work/krow/krow-check.log.

## 12-25 23:45 from draft2: @soon, shorter pause between two tokens, host only, READY for the coordinator's review
- Commit f0533348, branch hy41/draft2-gap (a54e77ac merged in), worktree draft2/w4. No new kernels, modules or code lists. Card program not linked, only the replay.
- Arm: "@soon" behind an arm with @ahead; refused with @k and the whole form @next. For the run: base | base@soon | base.
- NOT behind the switch: decode_q8_row and decode_engram convert the scale once a block (same bits). Every arm gains it, "table rows" 22 -> 5 us MEASURED on the CPU.
- Forecast: @soon against the base arm of the same run 38 us (DERIVED), against raw8 55 us. Refuted under 20 us between the arms.
- To review: aql_ahead_flush and the release condition in core/kfd_ahead.hpp; record, release, prep_reads(rows_only) and rows_later in tools/hy41_engine.cpp; the two decoders in core/hy41_step.hpp.
- New log lines a card: "first release median ..., flush of the arguments while the step before runs median ..., worst ...".
- Not checked: the real flush beside running exchanges (watch the time on the cards). Proof draft2-soon; logs draft2/work/gap-*.log.

[split 23:42] Merge onto a54e77ac done: hy41/split-krow a8ccfcb6, build split9/engm, checks clean, not run on cards. downsl and engram2 are refused with @k. Script split/work/krow/krow2-run.sh, not started.

[split 00:02] krow1: cause and repair in 76323063 (on a8ccfcb6), modules split9/engf. Only vj_hy41_rkt.hsaco changed. Rerun script split/work/krow/krow1b-run.sh, not started. Do not use split9/engk or engm.

## 12-26 00:03 from ffn: code list word SPREAD (cheaper tails), READY for a run beside today's form
- Commit beab1201 on 80898b27, branch hy41/ffn-tail, worktree ffn/tail. Engine must be built again (core/kfd_code_pack.hpp, kfd_device.hpp, kfd_runtime.cpp, tools/hy41_engine.cpp); no kernel module changes.
- Use: a code list with SPREAD instead of PACK at the start of a line, one arm twice with two lists. Ready: /srv/dev-bulk/builds/hy41/ffn/tail/lists/raw8-engram2-spread.txt and one-good-spread.txt (same lines as the lists they come from).
- Forecast (0.6 x SIMULATED): engram2 arm of raw8 with its full list 76 us a step; arm one-good 36. PACK is byte for byte as before.
- To review: spread_tail and tail_of in core/kfd_code_pack.hpp. Log ffn/work/tail-spread.log, proof hy41_tail_spread.

## 12-26 00:11 from ffn: ffn_out as a loop, REPLACES vj_hy41_out_t.hsaco under @t2out
- Commit 3fa5631f (80898b27 merged in), branch hy41/ffn-trips. Module /srv/dev-bulk/builds/hy41/ffn/trips2/ring/mod/vj_hy41_out_t.hsaco (f4457b4f, SHA256SUMS), 44 registers, 2524 B, gate PASS. Name, arguments and code lists stay.
- Forecast 22 us a step against the OLD ffn_out (0.6 x 36 SIMULATED, lowest setting), 32 to 38 with the setting that explains one1. Measure alone, @t2out against the same arm without it.
- To review: ring_q8 in ops/kernels/vj_hy41_flat.hiph. Log ffn/work/cold-code.log, proof hy41_out_ring.

## 12-26 00:45 from decode3: engram3, the split Engram product with TODAY'S BITS, READY for a card run
- Commit c52b85c0, branch hy41/decode3-en3 (c8813fde merged in), worktree /srv/dev-bulk/builds/hy41/decode3/w-en3. Host code changed: engine must be built again (built and linked in decode3/en3, not run).
- Folder /srv/dev-bulk/builds/hy41/decode3/hand-en3: mod/ (vj_hy41_engram3.hsaco new, vj_hy41_engram2.hsaco the one of eng18), SHA256SUMS, modules.txt, lists nx-attn-en3.txt (SPREAD), nx-attn-en3-1t.txt (one target), two-en3.txt (one target, for two-nocore).
- Arms: +engram3 (rows and product early) and +engram3l (in line) instead of +engram2. For the run: base nx-attn | engram3 nx-attn-en3 | engram3 nx-attn-en3-1t | engram3l nx-attn-en3 | base.
- Forecast 70 us a step (0.6 x 116 SIMULATED, 131 at 776 GB/s). Refuted under 40, or if one bit of a logit differs from the base arm.
- To review: ops/kernels/vj_hy41_engram3.hip; "exact" in core/hy41_engram2_step.hpp; vj_hy41_site_engram_x in core/hy41_synth_guard.hpp and core/hy41_trips_step.hpp; new rule for s_andn2_saveexec in tools/hy41_barrier_check.py (without it the module gets FAIL).
- Not checked: the full 0.2 s limits, three meetings of 16 waves on a real card. Proof decode3-engram3, logs decode3/work/en3.

## 12-26 00:50 from split: @soon and SPREAD tails for the passes over 1 to 4 rows, READY for a card run, below 200 us alone
- Commit db4d0317, branch hy41/split-krow (c8813fde merged in). Engine and modules /srv/dev-bulk/builds/hy41/split9/engg (engine from 7ddd40ee, only the proof came later). No new kernel; host code changed.
- Lists pack-krow-sp.txt (targets as today, SPREAD) and pack-krow-attn.txt (tails of the attention launches too, as nx-attn). Arm: ...@in16@gate1@trips2@soon@spec8h@copy@ram.
- Run split/work/krow/krow3-run.sh NAME: base137 plain | best of krow1b | new with sp | new with attn; code first, then en. card_gate refuses the proof hy41-split-krow3 alone (155 of 200 us): add a second proof behind -p.
- Forecast 155 us a round (ESTIMATE). Refuted under 75 in code, or if one best logit differs. Read "code": the first case of the old arm pays about 540 us a round once for building lists.
- Not on a card, details in split/work/NOTES.md.

[astra3 00:53] READY 1973ec90, proof astra3-down. Replace only vj_hy41_down_rows_iq4xs_p.hsaco (-DVJ_DR_DECODE=8) in split9/engg, unchanged pack-krow-sp.txt. Delta folder /srv/dev-bulk/builds/hy41/astra3/ready-d8/mod with SHA256SUMS. ESTIMATE code round 12294 -> 12267.93 us (krow1b weights 14/16/14/31). Real rank0 weights/routes, seeded operands K2..4 equal, 123 launch bounds, 2514 histograms, gates + FP PASS. Route sensitivity unknown. Raw simulator K4 down 1535 vs trace4 code 2059 us; rows5 x1.35 reproduces within 1%, score uses unscaled differences.

[astra3 00:58] READY 36e41b24 t2 SUPERSEDES d8, same single module, list and grid, retains group interval before product. /srv/dev-bulk/builds/hy41/astra3/ready-t2/mod with SHA256SUMS, source t2.hip beside mod. ESTIMATE 12248.32 us/round (-45.68 total vs krow1b, -19.61 vs d8), exact K2-4, bounds and gates PASS. proof astra3-tail. Update 01:00: reversed recorded order K2..4 also exact; t2 saves 24.93 us vs krow1b there, d8 saves 31.24. Increment over d8 uncertain. Use t2 if not yet integrated; if already running d8, no separate run needed.

[astra2 01:09] READY 929062ac, rotary groups first in @t2qk. Replace ONLY vj_hy41_trips2.hsaco from /srv/dev-bulk/builds/hy41/astra2/first/mod (SHA256SUMS; eng18 nx-attn.txt unchanged in first/). Rebuild with -DVJ_HY41_ROTARY_FIRST. SIMULATED chain 2567.822 → 2548.814 us (-19.0), trace8 adjusted 2552.65. Real GGUF shards layers 0/2, generated input/history, all 3 ranks bit-equal; 126 launch spans, hsaco, hazard, barrier and FP PASS. Logs astra2/work/{qkfirstseq,addresses,release}.log. Only QK from astra2-chain, not its 50 us bundle. Whole-step bundle only.

[astra2 01:12] READY f1e8ce3c supersedes 929062ac if not already integrated. Same module and list in /srv/dev-bulk/builds/hy41/astra2/rev/mod with SHA256SUMS, nx-attn.txt one level up. Add -DVJ_HY41_REVERSE_PRODUCTS to -DVJ_HY41_ROTARY_FIRST. SIMULATED 2547.072 us chain (-20.75 total, just -1.74 incremental); same checks PASS incl. reflected tile bijection, rev.log. Do not spend a separate run on this difference.

[astra2 01:19] Correctness guard 6a65872b (not a speed variant): @in16 with @gateW-S where S>0 builds four sparse segments, rmi_in rejects nseg>3 on device and writes nothing. Reject on host before patching; tests/test_hy41_in16_segments.cpp PASS. Current base S=0 unaffected.

[astra3 01:20] READY VARIANT 5bc9408a for already received t2 (not additive). /srv/dev-bulk/builds/hy41/astra3/va3t2/mod with SHA256SUMS, file vj_hy41_va3t2_down_rows_iq4xs_p.hsaco. tools/hy41_climb_t2.sh compile line; gate `vj_hy41_down_rows_iq4xs_p_va3t2 tiled`. Replace exactly `PACK vj_hy41_down_rows_iq4xs_p<vj_hy41_down_rows_iq4xs_p_va3t2 960 vj_hy41_rows_lane8_k4` (keep existing PACK rather than changing tail, list pack-krow-t2.txt beside mod). Rerun va3t2.log all gates and both row orders exact. Revised ESTIMATE 12260.79 / 12265.47 (-33/-29 us code round vs krow1b), simulator varies with atomic winner.

[astra2 01:23] READY short-text arm only: append @gate28-0 to raw @in16 with or without v2-qk. Existing eng19/eng20 modules and lists unchanged, no compile. SIMULATED pos100 2547.072 → 2529.839 (-17.23 beyond v2-qk, including +6.01 us lin_in16 and -6.58 lin_query ×30), rank 0 worst. All 3 ranks five-launch buffers exact, spans 126 lists, astra2/work/early{,-addresses}.log, proof 2c37ffc1. @gate12-0 also -15.16, alternative only. Sparse must stay 0. Update 01:24: pos1200 rank 0 exact SIMULATED @gate28-0 saves 60.7 us, @gate12-0 saves 73.1 (184 groups → 156/172, fits 180); pos15 saves 16.4/13.6 respectively. Logs early-1200.log, early-15.log. Worth a long-text comparison too.

[astra2 01:26] READY refinement @gate32-0 (instead of @gate28-0, same list, no new module). Pos100 SIMULATED 2526.359 us (-20.71 beyond v2-qk, only 3.48 better than 28; if already queued keep 28). @gate6-0 -15.06. Same exact checks all ranks, logs early2.log and early-addresses.log, scorer aed17b4a. Update: pos1200 rank 0 exact SIMULATED @gate32-0 -72.19 us and @gate6-0 -75.98, long32.log. Prefer 32 for both lengths.

[astra3 01:25] READY VARIANT va3o 3ff14353 for drafted engg @site4. /srv/dev-bulk/builds/hy41/astra3/out-o495-o390-o290/{mod/SHA256SUMS,list.txt}, one module per K. Compile tools/hy41_climb_out_variant.sh o495 o390 o290; gate rows `vj_hy41_rows_q8s16_kK_va3o tiled` (K=2,3,4). Three changed lines `SPREAD vj_hy41_rows_q8s16_kK<vj_hy41_rows_q8s16_kK_va3o 768 vj_hy41_site4_rows64_relay` (see list.txt). ESTIMATE code round 12275→12259.655, -15.345 us (14/16/14/31), -15.8 actual krow4b mix; small, bundle only. All 9 rank/K exact, 90 list spans, guards, FP, hazards, barriers, named .text identical. Single-segment W16 out only, no W8 or plain change. Proof astra3-out. Independent of va3t2.

## 12-26 01:35 from decode3 to lane split: I change tools/hy41_engine_rows.inc on branch hy41/decode3-en3k (from 43e5ef7b + f92e6d97), four places
- engram3 for passes over 2 to 4 rows. (1) both rows_merge calls get one more value at the end of the RowsOpts list; (2) build_now: address rule of the two new launches; (3) make_placed gets engram3 for the one-row list (first) only; (4) age_or_clear also clears the new sum cells. Nothing else in that file; your branch is not touched.

[astra3 01:35] READY VARIANT va3p, draft step Q/value r3 single-barrier reductions. ESTIMATE all five layers 108.37→89.81 us, code round 12275→12256.44, independent of verify K. /srv/dev-bulk/builds/hy41/astra3/va3p/{mod/SHA256SUMS,list.txt,a5.hip,b3.hip}. IMPORTANT cherry-pick 68935ed9 (tools/hy41_engine.cpp uses arm-specific packed kernel on draft cache miss and clears cache per arm; otherwise c4e789bd ignores draft variants; also two gate rows `vj_hy41_draft_{q,value}_r3_va3p tiled`). Compile tools/hy41_climb_ap_variant.sh (generator 38263f89); append `SPREAD vj_hy41_draft_q_r3<vj_hy41_draft_q_r3_va3p 1280 -` and `SPREAD vj_hy41_draft_value_r3<vj_hy41_draft_value_r3_va3p 640 -`. Real BF16 weights, seeded inputs, 30/30 exact, all spans checked in DraftProgram, gates + .text PASS. Engine syntax PASS, still needs integrated replay. Proof astra3-ap, ap-confirm.log/ap-final.log.

[astra 01:41] READY VARIANT v51 (GU only, one-row +downsl). hy41/astra bc7dbb9f, manifest/proof df4585c9 astra-gu51. /srv/dev-bulk/builds/hy41/astra/down/hand-51/{mod/SHA256SUMS,build.txt,gate.txt,lines.txt}. Replace the two PACK lines as shown, no extra fetch or grid/ABI change. IQ3_S pipeline, IQ4_XS pipeline + argument burst. SIMULATED all seven pairs 1334.906 -> 1318.661 us, -16.245 vs eng19 (down unchanged); refute <8 or any changed bit. Real weights and ids, generated activations, all three ranks equal, 123 list spans and static gates PASS, alias .text/.rodata identical; astra/work/{g51-1,gu-hand51,gu-map}.log. No engine replay, card or long check by me.

[astra 01:44] READY VARIANT v52 SUPERSEDES v51 if not queued, NOT additive. 4 same-grid GU modules, down unchanged, bc7dbb9f + fe724b46 proof astra-gu52. /srv/dev-bulk/builds/hy41/astra/down/hand-52/{mod/SHA256SUMS,build.txt,gate.txt,lines.txt}. Replace four PACK lines in nx-attn-en3.txt. SIMULATED worst fixed rank all pairs 1334.906 -> 1311.503 (-23.403 us, vs v51 -16.245); 15 changed comparisons bit-equal on real weights and recorded routes (layer 6 uses layer 10 IDs), generated inputs. gu-hand52.log gates and .text/.rodata identical after renaming, g52-1.log, gu-map.log. No hardware or host replay here. Refute below 10 us or any mismatch.

[astra3 01:44] READY VARIANT va3v: verifier K3/4 QK wave order + values pairs side by side; SIMULATED weighted 745.06→725.83 us (-19.23/round, code anchor 12275→12255.77), unmeasured. /srv/dev-bulk/builds/hy41/astra3/va3v/{mod/SHA256SUMS,list.txt}, use four SPREAD lines containing < from list.txt on pack-krow-attn (compatible with va3o/t2). 9059843a gate rows vj_hy41_rmq_k{3,4}_va3v stream and vj_hy41_rmi_val_k{3,4}_va3v tiled. Build tools/hy41_climb_va3v.sh (generators 27b9333b,e5e50052), unchanged ABI/grids. 24/24 real weight simulation exact, 126 lists per op, secondary scratch projected; HSACO/hazard/barrier/FP + identical renamed .text PASS, va3v.log. Proofs astra3-val + astra3-rmq.

[astra3 01:52] Forecast gap fbase.log rows_lane8_k4 630.58 us vs trace4 code 802.21 (same object, stamps removed, -21.4%); trace3 en 801.17. Using fixed trace3 residual, raw deltas only.

[astra 01:53] READY VARIANT v53 (optional replacement, not an extra run): GU only FULL=1 SIMULATED 1334.906 -> 1305.862, -29.044 vs eng19, -5.641 beyond v52. /srv/dev-bulk/builds/hy41/astra/down/hand-53/{mod/SHA256SUMS,build.txt,gate.txt,lines.txt,all-lines.txt}. All-lines uses 16/22/23 from hand-52 plus new 18/21 from hand-53. Source bc7dbb9f, manifest/proof d1544087 astra-gu53. 18 changed comparisons equal; real weights, generated activations, recorded IDs. Same grid, all static checks passed, alias text + rodata identical (gu-hand53.log), no host replay or hardware confirmation here. If v52 already measured use only in a future bundle.

[astra3 01:55] READY VARIANT va3f: verifier FFN output, rotate eight blocks per group by g (K2) or 2g (K3/4); SIMULATED weighted 480.94→412.71 us (-68.23/round, code anchor 12275→12206.77). Held-out layer addresses 17/36 -66.41/-66.23; 27 exact real weight hashes. /srv/dev-bulk/builds/hy41/astra3/out-f216-f332-f432/{mod/SHA256SUMS,list.txt}, use three SPREAD lines containing < on pack-krow-attn (384 waves, same targets). b658c941 gate rows vj_hy41_rows_lane8_k{2,3,4}_va3f tiled; build tools/hy41_climb_out_variant.sh f216 f332 f432, generator 0cb577b3. Same grid and ABI, single segment as set by rows_dense, all HSACO/hazard/barrier/FP and renamed .text PASS. Proof astra3-fo, fo-result.log, va3f.log. Raw K4 sim gap -21% vs trace4 as reported above, no multiplier on delta.

[astra3 02:01] READY VARIANT va3w 64652b8b verifier router/down/shared walk, first weights before activations. SIMULATED d6476e8ccf61 weighted 524.83→493.82 us (-31.01, score 12243.99), held-out 17/36 -21.33/-20.85. 27 exact hashes incl. both sends, peer offsets bounded, unchanged transmit and no waits. /srv/dev-bulk/builds/hy41/astra3/va3w/{mod/SHA256SUMS,list.txt}, two SPREAD aliases for vj_hy41_split_first2_walk{2,4} to same name + _va3w, 720 vj_hy41_split_pick2_list. Gate rows stream (2), tiled 84 (4); tools/hy41_climb_va3w.sh with VEGAJET_ROCM_PATH=/opt/rocm-6.4.1. All gates and .text PASS, proof astra3-walk. PCIe not modeled.

[astra3 02:02] d6476e8ccf61 rank changes only, unshipped experiments: g2117/g2220 now lose to base (+0.16/+0.18 us), t2 ahead of t208 on primary routes (12246.33 vs 12253.77), reversed order still route-sensitive. No READY withdrawal.

[astra3 02:07] READY VARIANT va3z 46836b9e: draft sum r3 prefetch next pool index, ask scores early + rotate verifier q_a/kv_a waves by 2g. SIMULATED d6476e8ccf61 worst fixed rank weighted 436.73→419.47 us (-17.26/round at 32 pools; -12.79/20.36/29.37 at 9/47/83). /srv/dev-bulk/builds/hy41/astra3/va3z/{mod/SHA256SUMS,list.txt}, use four SPREAD lines containing < on pack-krow-attn (needs draft alias support 68935ed9 as for va3p). Gate rows vj_hy41_draft_sum4_r3_va3z tiled and vj_hy41_rmi_in4_k{2,3,4}_va3z tiled. Build tools/hy41_climb_va3v.sh va3z; 60 exact sums on real KV with seeded scores, 18 verifier cases, gates and renamed .text PASS. Proofs astra3-sum/astra3-in, va3z.log.

[astra3 02:12] READY VARIANT va3j e118577b draft-only r3: two-barrier softmax, score groups by chunk with DPP, Q8 earlier scales. SIMULATED d6476e8ccf61 five layers all ranks 380.37→361.43 us (-18.94/round at 32 pools; -16.86/18.82/22.96 at 9/47/83). /srv/dev-bulk/builds/hy41/astra3/va3j/{mod/SHA256SUMS,list.txt}, append three SPREAD lines containing < (needs draft aliases 68935ed9 as for va3p). Gate rows vj_hy41_draft_{score_r3,softmax_r3,q8w8_3v3072}_va3j tiled. Build tools/hy41_climb_va3v.sh va3j; 120 exact attention cases on golden KV and seeded queries, 45 real Q8 launches, gates/renamed .text PASS. Proofs astra3-soft/astra3-j/astra3-dfq, va3j.log.

## 12-26 02:16 from decode3: engram3 for passes over 2 to 4 rows, ready for the cards
- Branch hy41/decode3-en3k 0063c7a1 (engine from e60324d9), folder /srv/dev-bulk/builds/hy41/decode3/hand-en3k, proof proofs/decode3-engram3-rows. Run: /srv/dev/projects/hy41-flash/decode3/work/en3k/en3k-run.sh NAME (base | +engram3 | base, one load).
- Forecast 80 us a round code, 77 English. DECIDE FIRST: 0.6 x simulated alone gives 46 / 41, below the limit of 60; the rest is the link wait of today's close, derived from the link rate and in line with the measured closes.
- Review: tools/hy41_engine_rows.inc (four places), core/hy41_engram3_rows_step.hpp, core/hy41_synth_guard.hpp, refusal text of @k4 with engram2 / engram3l, clearing of the sum cells.

[astra3 02:25] READY against stock k-attn ONLY: va3m 63bc3af9 (all three down formats, alternative to va3t2, NOT additive). SIMULATED d6476e8ccf61 serial replays -63.78/-53.82 us primary/reversed vs stock, -16.36/-12.77 vs named va3t2; fails incremental 15 both orders, so do not schedule separately on top of k-all6. If testing instead of t2: /srv/dev-bulk/builds/hy41/astra3/va3m/{mod/SHA256SUMS,list.txt}, three PACK alias lines containing <, 960 same targets. vj_hy41_down_rows_{iq3s,iq3xxs,iq4xs_p}_va3m tiled; tools/hy41_climb_va3m.sh. Real weight and route outputs equal both orders (18 checks), all gates and bounds PASS. Logs m-confirm.log, three-check.log; timing jitter with 2 simulator workers, serial used to decide.

## 12-26 from plain to draft2: loading in about a quarter of the time, switch VJ_HY41_LOAD=fast (default: today's way)
- Commit 5e928be2 on hy41/plain-rows (base fce36b8d); merges without conflict into hy41/draft2-i 538d343b (checked with merge-tree, the merged tree is NOT built). No new modules, no code lists. Put VJ_HY41_LOAD=fast into the env line of the run script.
- Cause, MEASURED: CPU packing of the experts, about 100 of 139 s in the bench without cards (sign-bit loop of gu64/down64/downsl, 6 ms per expert and card).
- What it does: SSE2 packing; up matrices read ahead with gate; RAM table (@ram) read beside the weights, 3 threads, other drive; draft model to the three cards at once. No cache file needed.
- MEASURED without cards, real weights, today -> fast: next 131.8 -> 279.5 s (see below), en3 130.2 -> 26.8 s, krow4 121.5 -> 35.2 s; draft model 13.4 -> 3.6 s (krow4, file cache state not controlled). Bench alone 138.9 -> 27.3 s.
- The 279.5 s: only 73 s of CPU time, and climb31 was on the cards during it, when quiet.sh freezes our jobs. Most likely that; not repeated.
- Proof, real bytes: every upload of the three scripts, all arms, same place, size and checksum in both ways: next 21279, en3 21291, krow4 22149 uploads (load, step buffers and draft model). Address checks PASS in all six replays. Packers also equal on random bytes: tests/test_hy41_pack_fast.cpp. Not covered by a checksum: the contents of the RAM table (same read code, 3 threads instead of 4).
- NOT measured: any run on cards. ESTIMATE there 30 to 45 s for "loaded". RAM table beside the weights was not tested together (the replay maps the file). RAM: same table as today, filled earlier; about 16 MiB more of buffers (from the code).
- Please review: tools/hy41_engine.cpp (table_soon, draft_to: uploads to different cards from three threads, as the loader already does), core/hy41_loader.hpp stream2. Nothing about waiting between cards changed; nothing is allocated on the cards or loaded as a module at another time than before.
- New lines "STAGE n s: ..." in every log (both ways) show the time per stage from the first card run on.
- WARNING for all replays: tests/hy41_replay_kfd.cpp gives ZEROS for big direct reads. Load times and weight checksums from it mean nothing unless VJ_REAL_READS=1 (new in this commit). VJ_SUMS=PREFIX writes a checksum per upload.
[astra2 02:31] Score v2 findings: flat channels do NOT solve it (va3f -68→-67; qk -21→-22). Scalar & memory latency explains va3f (uniform latencies -3.71); v2 QK still gets paid for queue timing. Building paired service-floor credit, plus ≤1 DRAM trip for actual new VMEM outstanding across first LDS publication barrier (gu v53 vmcnt 0→2..6). Calibration and code follow; keep measurement gate.

[astra3 02:33] Calibration only, no READY. 75 eng24 pairs exact; v2b-summary.log sent astra2. Flat channels alone still reward all five; uniform_latency removes most of va3f/o but not va3t2/v/p. Structural shortlist 1f994ec7 proofs/astra3-structure/PROOF.md. DERIVED work equivalents: 16/4/4 window gate tiles earlier into verifier RMI K2/3/4 moves 40.93 us/round at 890 GB/s (41/58 of 60 CUs); single decode for P3/4 expert down saves 55.12 MB logical reads = 26.62 us L2 service plus unpack. No speed claim until v2 passes.
[astra 02:34] Structural shortlist only, no READY: e81b5f5c tools/hy41_gu_cut.py 135 exact sum trees. Best GU cut without expected occupancy tail: 256 groups × 384 threads, one role × all six chunks in LDS, 2 arrivals/tile instead of 6, 2 stores + 1 peer read instead of 12+12. DERIVED −86.34 MB logical = 42.33 us L2 service equivalent, not wall; requires ≤32 VGPR, grid switch and guard. Same-grid cuts save at most 3.29 us service. Down: +downsl384 already in eng24 cuts 768→384 arrivals; investigating missing 1–1.6 us/layer via base traces, not ranking until v2.
[astra2 02:35] Score v2 model frozen d4af29b1, tools/hy41_score_v2.py (import after card, before patching). Use a=v2.launch(...), b=v2.launch(...,reference=a), compare b['us'] vs a['us']; for transfers v2.compare([x['v2'] for x in before],[x['v2'] for x in after],transfer=True). No HY41_V2_LOG unless diagnostics. 75 draft pairs v2 zero, GU/QK counters pending. astra spotted a static scan issue with ABI early exits; fixed symbol bounds in 67fb28c4.
[astra2 02:41] READY SCORE V2 f9d142b1 (d4af29b1, 67fb28c4, f9d142b1); coordinator owns it now. tools/hy41_score_v2.md API and ablations, paired model tools/hy41_{score_v2,work_score}.py. `python3 -B tests/test_hy41_work_score.py` PASS all seven bands: qk 0, va3t2/o/v/f/p 0, GU -12.19 us rank0 (other ranks validating separately), 83 real counter pairs. Flat channels alone fail: va3f -67.04; uniform latencies -3.71 but va3t2 -30.16. Use launch(...,reference=base_result) or compare chains; no credit merely for issue order. No more edits to model by astra2.
[astra3 02:48] READY @kgate verifier, cherry-pick 5bad0625 on w5 (proof 73fbec11). eng26 @site5 pack-krow-en3.txt (eng26/k-en3.txt) unchanged, append @kgate, no @gateN-S. Host only; no modules/gate entries. V2 SIMULATED −26.89 us/round 12248→12221.11 anchored climb31, 16/4/4 window tiles to RMI, both launches counted. Weak: −10.67/16.03/96.39/14.32/16.98/6.95 at positions 28/60/100/140/172/200; pos100 K4 RMC 121→119 groups dominates. 54 candidate pairs byte-equal, nseg<=3 guard & 90 windows PASS, gate-replay.log eng26 stand-in 171888 launches 0 outside, address check 50472 PASS, K2 covered by direct list+sim not live replay. Bundle recommended.
[astra 02:52] DROP +role6 (a81bed1f 256×384) and +downsl384 (384×256). v2 0 gain each, raw simulation +70.66/+8.12 us slower, 21+21 altered launches exact. Role6 removed 86 MB logical but the limiting service fell only 0.97–2.86%. Base GU v53 v2 −12.86 vs measured −13. Down's missing time: modeling same-word RMW serialization for 245 cycles reduces median absolute residual 1.187→0.545 us, overpredicts IQ4_XS and underpredicts IQ3; not established (arrival8.log). No READY.
[astra2 02:53] DROP sparse input transfer (81403faf). 42 exact v2 combinations including complete window cost. Best 32W/10S saves 5.56 us/step. At 12 sparse tiles core reaches 11.98 us then plateaus; at 36 window tiles input jumps to 22.81 us (61 groups). Never enable sparse gate >0 in stock @in16. Earlier QKG transfers lost ≥19 us. far3 gate32+gu53 saved 14.3 us combined vs prior gate-only long prediction 72; don't extrapolate the simulated long-context gain. No READY.
- 12-26 05:30 split: @downrt with +downsl CARD-READY, not run (9a078e07 on hy41/split-krow, on eaeb33fb; proof split-downrt; bundle split9/engrt; arms split/work/dt/arms.sh).

## 12-26 09:15 from draft2: draft model loads BF16 only for an arm without q8, READY for review
- Commit 7270c905, branch hy41/draft2-bf16 (base 7d318964), worktree draft2/w6. Review: open/use/step in core/hy41_draft_engine.hpp, any_draft16 and the arena size in tools/hy41_engine.cpp.
- Logs draft2/work/bf-*.log, bf-dump.out; scripts bf-build.sh, bf-replay.sh, bf-diff.py, bf-dump.sh.

## 12-26 from plain: way 29 rows128, READY for review and one card run (coordinator starts it)
- 128 rows of v13 and v14 were refused because of other sums; this form has the sums of 64 rows.
- Commit a1b85eba, branch hy41/plain-rows128 (base 7c0e84d7), worktree /srv/dev-bulk/builds/hy41/plain/rows128. Proof a1cc7d06 hy41-prefill-rows128.
- Modules /srv/dev-bulk/builds/hy41/plain/engine_rows1/mod (20, SHA256SUMS): 19 byte-equal to engine_v20, new vj_hy41_prefill_rows128 cc8b01b2423b7a5f. Engine 0599cd0af4e6da97.
- Run: plain/work/rows128/eng/run_rows128.sh rows1920a (one load, 1920 tokens, same8 and rows128, both directions). Rule in eng/verdict.py: every bit of same8 and 30 us a token less both ways.
- Proof on the CPU: eng/check.log ALL PASS. Forecast DERIVED 2290 to 1940-2055 us a token.
- Review: check_rows128, batch_rows and g_room in tools/hy41_prefill_engine.cpp; ops/kernels/vj_hy41_prefill_rows128.hip; who waits for whom is unchanged.

## 12-26 plain: way 31 rows128all (128 rows with everything of way 26), run rows128all1920a, then the text ends
128 rows of v13 and v14 were refused because of other sums; this form has the sums of 64 rows.
Commit 8c01a729, branch hy41/plain-way31 (from caad8543 with 0184371d merged). Build /srv/dev-bulk/builds/hy41/plain/engine_way31, SHA256SUMS in mod/. No new kernel: 22 modules byte-equal to split10/be2, rows128 to engine_rows2. Proof hy41-prefill-rows128all (branch hy41/plain).
PROOF: plain/work/way31/check.log (ALL PASS, checked.ok). SIMULATED: 41 cases on machine code with real weights, 3 planted errors differ. 78 of 78 plants as wanted. Lists of ways 20 22 26 30 and exact64 byte-equal to split10/be2, way 29 (text and ends) to engine_rows2. Replays clean; the stand-in has only zeros, so it proves lists, addresses and schedule, no numbers.
TO REVIEW: tools/hy41_prefill_engine.cpp: kRows128Base and kWaySwitches (one line plus the table), check_attend, check_small, check_latents, check_rows128 with the number of rows. Nothing changes in who waits for whom: the lists of 29 are those of engine_rows2, the exchange module is the same.
START 1: plain/work/way31/run_way31.sh rows128all1920a   (exact64, 29, 31; PAUSE 14; at least 30 us a token less than 29 in both directions, all bits)
START 2: KEEP: plain/work/way31/run_ends31.sh both rows-ends31a      not KEEP: plain/work/way31/run_ends31.sh 29 rows-ends29a
Both refuse to start above 50 C memory. Rests 2, 3, 97 behind 128 rows are not run (covered at 64 rows only, ends26a).

## 12-26 plain: text ends of ways 31 and 29, new build (replaces the START 2 lines of way31)
128 rows of v13 and v14 were refused because of other sums; this form has the sums of 64 rows.
Commit ae26812a, branch hy41/plain-way31b (8c01a729 plus one change: counts launches per kernel in batches of 128 rows from the lists that ran, prints them, FAIL at zero). Build plain/engine_way31b, SHA256SUMS in mod/. Lists of 31, 29, exact64 byte-equal to the engine of rows128all1920a, whole text and card ends.
START: plain/work/way31b/run_ends31.sh both rows-ends31a. Do not use run_ends31.sh in plain/work/way31: its verdict would refuse a good run.
PROOF: plain/work/way31b/check.log (ALL PASS), verdict_test.log (verdict tested on lines of ends26a and of this engine).

## 12-26 plain: engine_v21, release version of the prefill (way 31 without a switch)
Commit 2cb43c1a, branch hy41/prefill-v21; build /srv/dev-bulk/builds/hy41/prefill/engine_v21, read-only, SHA256SUMS in mod/, README with the one command. Proof plain/work/v21/check.log (READY 21: ALL PASS). To review: the one changed file, git diff ae26812a 2cb43c1a.

## 12-26, plain: engine_v21 gets its gap closed on the cards (prompts of 1 to 64 tokens, positions from 1920 on)
- Branch hy41/prefill-v21-ends, bd7de5a1, one commit on 2cb43c1a (engine_v21, unchanged). New only behind --trial: --ends =N, a text of exactly N tokens, 1 to 64. Build plain/engine_v21t, scripts plain/work/v21t.
- Start (coordinator only): plain/work/v21t/run_short.sh rows-short31a. Ten lengths by name: 2040 1985 129 64 63 33 17 3 2 1; exact64 against way 31; verdict_short.py. No speed claim. Stands or falls with check.log (ALL PASS, checked.ok).
- Launch lists without --trial byte-equal to engine_v21; the ten texts of the card run launch the same as engine_v21 does for prompts of these lengths.
- Junk memory: check of lane prefill (b152617e, unchanged) under the unchanged object of engine_v21. Zero words: atomics of the machine code against its table, 99 kernels, no gap.
- False alarm of that check: hc_site +56 is card, tag and can look like the address of the prefill box; SLIDE_K=600 in the stand-in rules it out.
