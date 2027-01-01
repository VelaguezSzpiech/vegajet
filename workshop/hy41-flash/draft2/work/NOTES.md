# Lane draft2 (branch hy41/draft2, worktree draft2/src). RACE since 11:05 (RACE.md): whole speed WITH drafts, text equal to plain decoding, only MEASURED counts
Do not read draft's or mtp3's folders. Open: CARD-LOG.tsv, GAPS-REAL.md, COMMON.md, lanes attn, ffn, core, split, balance, prefill, synth.

## STATE 12-25 13:40 (race MTP; k = 4 is the main target, k = 3 second: tool text accepts .821 / .623 / .424 = 1.87 of 3, coordinator)
- rows1 (13:08): base arm finished, first @k2 pass stopped on the host: several submit_batch inside one pass, the runtime allows one open completion signal. Fixed: parts go out with ring_doorbell, one submit_batch at the end (f44214d9).
- rows2 (13:21): start-up fault of card 0 (COMMON.md rule 9), no arm ran. The job before had ended 140 s earlier.
- rows3 = the same four arms with VJ_VA_SLIDE: branch hy41/draft2-rows2 7b2b3a72, program /srv/dev-bulk/builds/hy41/draft2/eng2/hy41_engine, script rows3-run.sh. Needs the CPU replay (check/replay.sh K, log check/replay-rows3-K.log) and the lane opened by the coordinator.
- rows3 (13:33): base arm complete, first @k2 pass: status 0, but no best token for row 0. CAUSE: thresholds of the output head (HeadArgs.thr) exist once per card, row 1 overwrote those of row 0 between screen and pick.
  Reproduced with the real head kernels (tests/test_hy41_rows_head.cpp), cure: own thresholds per row (rows_own_thresholds). My list test had skipped addresses it did not know; now all shared arguments must be on tests/hy41_rows_readonly.txt.
  NOT shown on the CPU: layers and exchange with two rows on real weights.
- rows4 = the four arms again with the cure: hy41/draft2-rows2 9abf9cab, eng2. Needs replay log and the coordinator's yes.
- rows4 state 13:55: submitted once (work/rows4-submit.log), waits for cards below 50 C. Replay PASS (check/replay-rows4-127.log). Long case has 600 tokens; position 1200 with several rows stays open.
- rows5 state 14:00: engine eng (bf5c2473ef6c, from 7fe63251) built, replay PASS (check/replay-rows5-127.log). Missing: rowsim/sim.sh (merged kernels, newest simulator, waits for a slot) -> cpu_check + simulator in the proof -> loop.py CPU -> run line rows5-run.sh to the coordinator BEFORE any start.
- NEXT, @attn: worktree /srv/dev-bulk/builds/hy41/draft2/w3, branch hy41/draft2-rm. mtp3's rm kernels (in4, qk, core, val) with an own row distance per buffer. Pass at k = 4: 1863 launches single, 1614 with @many, 1110 with @many@attn.
  Strict gate PASS. Arguments of every row given back exactly at 10 positions. NOT yet: bits and times in this form (work/rm-probe.sh, logs work/rm/), engine build, proof, card run.
- rows5 = plus @many (out, ffn_out once per pass), proof hy41-draft2-krows, claim 3684 us a pass at k = 4. Build in .../draft2/eng, module folder there has the row kernels.
  @exp (experts once per pass) is coded, bits equal on the CPU in all five formats (work/gu/), but NOT claimed: simulated 66 (IQ4_XS), 83 (IQ3_S), 89 (IQ2_S), 87 (IQ3_XXS), 83 (IQ2_XXS) us at k = 4; x 1.26 to 1.38 this is no gain over four single launches (about 108 us) except IQ4_XS.
- Tags of the mixing sites repeat after 780 passes: a loop with varying k must run all 4 rows at least every 512 passes (stale cells). rows3 and rows4 cannot meet the case. To build into the loop with real drafts.
- Q8_0 draft weights: /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors (0.92 GB, was 1.70), decodes to exactly the evaluated weights (q8check.log). Loader and kernels for it: after rows4.
- Names and buffers agreed through draft/work/INBOX.md (answer open).

## PAUSE 11:55 (BUDGET.md), go on after 13:00
- gu64 stays OFF (fails the accuracy rule on one text, coordinator). My arms do not have it.
- NEW, k rows in one pass, exact by construction: core/hy41_rows_step.hpp (list of the plain step once per row, own row buffers, shared caches, launch by launch; mixing sites merged into vj_hy41_site4_rows[64]).
  CPU: tests/test_hy41_rows_step.cpp PASS (k 1 to 4, positions 4 to 2040: 155844 address words, 0 bad; shared are only caches and inboxes). 525 / 971 / 1417 / 1863 launches for k 1 to 4; the queue holds 2048.
- NEW, loop in the engine: arm form @k1..@k4 (with @card and @send or @lines, without @ahead), [@serial]; tools/hy41_engine_rows.inc. Given tokens run in groups of k; new tokens with drafts, for now those
  that the first entry made in the same case, every fifth spoiled on purpose (tests rejection). The engine's EXACT line compares the best logits of every position with the plain arm. --profile gives parts per launch.
  COMPILED without errors (log work/build-eng.log): /srv/dev-bulk/builds/hy41/draft2/eng/hy41_engine. No card run yet.
- NEXT: 2. module folder: bundle of attn (/srv/dev-bulk/builds/hy41/attn/lin/bundle/mod) + site4_rows, site4_rows64, code lists for the @k arms (without @siteN at first).
  3. run line to the coordinator (new exchange: cells of k rows, split boxes per row), -m exact, one step first, then plain arm against @k2, @k3 in one load with --profile.
  4. rank the parts; replace k copies by k-row kernels: gate/up (balance), down, out, attention input, ffn_out (ffn). 5. connect the draft model instead of the stand-in drafts. 6. stage C (Q8_0).
- Omission runs were cut off by the restart; layers 4, 3, 2 are refuted, layers 1 and 0 not finished and not worth repeating.

## STATE 11:07
1. Draft step. Stage A (3 block rows, draft's kernels, common start bee4ec61) and stage B (mine, f44057a9: arm +half+screen) are written.
   B on the CPU, real weights, from the reference hidden rows (work/tail.sh): same tokens; confidences bit-equal to +half alone and at most 1e-6 from the reference, short and at 2048.
   Exact rows per card and slot: 1 to 31 in the two cases; whole tool call text (339 slots): median 4, 90 % 9, max 29 on the busiest card. English and code not counted yet.
   No whole-step run and no simulation of B yet. Forecast 2021 us short, 2462 at 2048 (ESTIMATE).
2. Stage C: Q8_0 draft weights. Owner's yes in chat, passed on by the coordinator: draft model only, main model unchanged, BF16 stays selectable.
   File to /srv/ai/work/hy41-draft-q8/ with sha256 and a note on source and tool. k_b, v_b and lc_out stay BF16. Not started.
   Accepted of 3 (CPU), Q8 / BF16: English 1.592 / 1.578, code 1.946 / 1.949, tool call 1.858 / 1.867.
3. Verify step and loop, my design: list of the plain step built k times (own row buffers, position a+m, shared caches), interleaved launch by launch = exact by construction;
   then a merge pass turns k equal launches into one k-row launch, kernel by kernel, each bit-equal to the one-row kernel. Host loop: draft, choose k, verify, compare argmax, accept.
   k-row kernels that exist: sites (synth vj_hy41_site4_rows), gate/up (balance vj_hy41_gu_s64_rows), down, out, attention input, ffn_out (ffn). Missing: router + choice, lin, core, values, engram, head.

## STATE 12-25 14:40
- rows4 (single launches, k = 2, 4; k = 3 incomplete): 0 logits differ in 7 of 7 cases. Pass 15.0 / 22.3 / 29.6 ms for k = 2 / 3 / 4, one row 7.9.
- rows5 (out, ffn_out, attention half merged): 0 of 420 differ, two cases. k = 4: 29.61 -> 21.70 ms MEASURED. No trace: the engine traces the LAST arm of a load, that was base. Put the arm to be traced last.
- Real drafts: tools/hy41_engine_rows.inc, arm form @spec (@spec8, @spec8h) with @k2..@k4, threshold --spec-conf. Draft and verify take turns. Lists of a pass are built beside the draft step (build_early); VJ_HY41_EARLY_CHECK=1 compares them with lists built in the pass.
- Trees: w3 = hy41/draft2-rm f56b0ce6 (eng6), w2 = hy41/draft2-h 1dc9adee with draft's int8 head (eng7). Run scripts spec1-run.sh, spec1h-run.sh, exp1-run.sh (everything merged, traced arm last), replays check/replay6.sh, 7, 8.
- Simulated bits, newest version: gu_s64_rows six formats k = 1..4 (s64sim), split_first2_rows and split_pick2_rows (splitsim/bits.py; card.launch needs dry=False, or it writes nothing and every comparison is "equal").
- gu_s64_rows at k = 4: 52.6 to 59.3 us per layer simulated. The means over k = 1..4 (37 to 40 us) are not the time at k = 4.
- Experts for several rows are with lane split now (coordinator, 14:31).
