# NOTES clrace3
- WORDING (26 Dec): p1m, p256k and m1m are "a real tail on a built state" (iq_far_state: a real 20K text repeated, a real 12K tail turned to the new place). No text of 256K or 1M words was ever read. Every "at 1M" or "at 256K" below means that.
## State 2026-12-25 11:40 (pause until 13:00, UPDATE 147). CPU only, no engine code changed, no card run
Only 16 texts have recorded drafts (6 prose, 6 code, 4 thinking). The 33 held-out texts of accept hold expert routes, NO drafts.
Costs from c8_m25_ab_m14 (target + Engram, rows 1..6): 11.55 19.26 22.58 26.90 31.40 31.36, draft 2.6, commit 0.96 ms; the model gives 912 ms for the c8 step list, measured 966 (6 % too fast).
- ceil.log, DERIVED prose: rows chosen with the future known 112.6 tok/s; 170 needs every cost x 0.66 with the future known, x 0.54 with a real rule (6.3 10.5 12.3 14.6 17.1 17.0 ms).
- v3cmp.log, DERIVED, texts held out for my fits: engine rule 88.5, my rule 89.8 (prose). The choice of rows is used up. The engine rule's constants were fitted by accept on these texts, so its figure is not held out.
- pol2.log, DERIVED prose at today's costs: tail of an old draft 89.6, body beside the step at no cost 90.6 (at +0.5 ms 89.4): dropped.
  Wrong rows leave at 40/60/80 % of the layers with a PERFECT verdict: 94.4 / 92.9 / 91.5. A real verdict is not known; needs mid-layer states.
- lag.py: first draft word right 0.68 fresh, 0.55 / 0.47 when the draft is 1 / 2 words old.
Running: know.py -> know.log; topk.py (first try killed at its 5 GB limit at 11:46, now smaller pieces) then boost.py -> boost.log.
Next: read both logs. Gain of boost under 2 % of tokens per step = drop (c) as well.
- know.log, DERIVED, held out: draft state or target state added to the estimate makes it worse (word 1 loss 0.3165 -> 0.332 / 0.335, AUC 0.902 -> 0.896 / 0.898): dropped.
- boost.log, DERIVED, held out (replay now equals the recorded chain): context words in the draft scores, accepted words per anchor prose 1.581 -> 1.562, code 3.71 -> 3.64: (c) dropped.
- lens.log, DERIVED: the output head on the state after layer 37 names the next word in 51 % of prose places (38: 62, 39: 71, end 100) and would throw out 45 % of the right first draft words. A middle layer is worse, so (b) rows leaving in the middle is dropped with this verdict; a trained verdict is untested.
- need.log: step costs that 170 tok/s needs with a real rule. A fresh draft needs the last chosen word, so it cannot run beside the step that chooses it; the column "hidden beside the step" of GOAL-PATHS.md B holds only for the commit.

## Cycle 2 (13:05 to 14:10), draft + commit
- v8ab1 (MEASURED, speed run): old body against body v8 + deferred commit, depth 5: step minus target and Engram 3.06 -> 2.73 ms (prose1), 3.36 -> 2.50 (prose_p512). Acceptance fell: 2.44 -> 2.32 and 2.88 -> 2.71 tokens per step.
- Cause: vj_dspark_rope_tab compiled for 128 threads, launched as one group of 256: entries of draft row 4 never written. Shown by the REAL module in the simulator (attnwhere.cpp: only row 4, only values 448..511), not by the CPU test (emulates 256 threads, and had no case with five rows). Fixed in 37363ab8, modules mods/body_v9; bitcheck9: all kernels fails=0.
- exact9 (exactness run, times are no gain claim): body v9 keeps the same rows as the old body at 38 of 39 positions of prose1. With all kernels new, x differs by about 9 % (relL2) from the old ones although each kernel is equal to 1e-7: INT4 activations and FP8 rounding flip. Same with u4 alone; fuse alone is bit-equal.
  In prose_p512 the diagnosis arm of the first text stayed on (stale object, see below): its old/new comparison there is void.
- read() of the draft made nine launches one after another, never in any timer: 92 to 97 us. In the batch: 1 us.
- build.sh compares times: a source edited DURING a build looks older than its object. Touch it before the next build.
- wgcheck.py MODULE_DIR TIMELINE.tsv finds launches with more threads than compiled for; none in mega15e-trace, trace1, side1.
- Row rule (tables.log, width.log, DERIVED, 6 recorded texts, draft+commit 2.37 ms): see INBOX of accept.

## State at the reset (25 Dec, 14:06), track rule in TRACK.md
- v9held was cancelled before it started: no result, no draft_tl.tsv. The repaired body v9 has NO measured speed; loop stands at CARD. Ready to repeat: work/go10.sh (binary c6, arms 31,37,36). go9.sh is the older version, do not use.
- Off by default, in no card run yet: arm 35 (new start costs), 36 (timeline of 12 drafts), 37 = 35 + rows of draftless steps committed together (set_lazy_commit; CPU test test_dspark_lazy_commit PASS), 38 = 37 + set_own_add (vj_dspark_tp3_ar_post_own, one adding card per tile; CPU test bit-equal for cards 0, 1, 2; strict gate PASS, 36 VGPR; modules mods/body_v10). Gain of 37 and 38 unknown. Arms 35, 37, 38 need body_v9 or v10, 38 needs v10.
- Card 1 has PCIe 3 x8, cards 0 and 2 x16 (read from sysfs).
- Builds: c6 = arms up to 37 on 9ddc48ad; c8 = arms up to 38 on staging f64b517d.
- Track 3 start: base 82.0 tok/s with drafts, 77.3 plain, 20 held-out texts (accept). Some texts differ from plain (first half: 7 of 10 equal, second half: 8 of 10). Row rule tables: tables.log, width.log (DERIVED).

## Track 3, adaptive drafts (from 14:25)
### Rule for "near tie", fixed 25 Dec BEFORE any data of it was seen
First token where the draft arm differs from plain, answer token i. Both arms are replayed with full logits: plain twice (A, B), the draft arm with exactly its own steps, rejected rows included (D). d = token of the draft arm.
NEAR TIE only if all four hold:
1. the replays give the same tokens as the timed arms (otherwise NOT REPRODUCED, counts as not passed);
2. gap = A[top1] - A[d] <= max|A - B| at i + 0.15. 0.15 = largest sum of both margins at a flip between one and six rows in the earlier REPEAT runs (rep2, rep-prose2: 0.0867 + 0.0596 = 0.146);
3. relL2(A, D) at i <= 0.14 (largest value of six rows against one row with one expert order in those runs: 0.139);
4. every row finite, same position.
Anything else is a JUMP = fault in mask, KV or verify until explained. Logged besides: max|A - D|, top-1/top-2 margin of A and of D, max|A - B|.
### What a step without a draft costs (MEASURED, v8ab1 + exact9 step logs, without Engram wait)
Other than the target: plain 0.20-0.25 ms, draftless step in the draft arm 0.23-0.26 (new body, deferred commit), 0.46 (old body). Draft made and one row chosen anyway: 2.7 ms on top of 12.
Per text on held20 (MEASURED): 7 of 20 texts below plain, worst -7.8 %. Knowing the better arm per text would give only 83.1 against 82.0 tok/s.
### Built (arm 40 = dspark-adaptive2, off by default; binary c9; core/offload/ram_draft_guard.hpp)
Base arm 37 (body v9, early start, rows of draftless steps committed together, start costs of today) plus an account against plain decoding and proposals from repeated text.
SIMULATED with the real loop, 16 recorded texts, measured step times (sim_guard.cpp, sim_final.log), held-out texts not used:
- Rows chosen per step already follow the user's order (1 / 2-4 / 6). More than 6 rows is impossible: the verify step takes 6 at most, and verify kernels are off limits.
- Tight accounts (6-55 ms) are WORSE: up to 57 % of 64-token windows more than 1 % below plain against 9.8 % today, because drafts stop after a bad start. Stricter margins for drafts or rows and pauses after a miss: no fewer slow texts, up to 2 tok/s less.
- Prose, 64 tokens: today 87.5, adaptive 87.5 tok/s; 9.8 and 9.4 % of windows more than 1 % below plain. 150 tokens: 0 and 1.2 % of windows. So falling below plain is a matter of the first 64 tokens. NEVER below plain is not reachable with drafts on: every try can lose.
- What the account gives is a cap: 70 ms + 0.5 % of the text. Sure but wrong drafts: 9364 -> 93 ms lost over 400 tokens.
- Repeated text: 6.00 tokens per step without the draft model (test_ram_draft_guard); opens only after 8 repeated tokens, because shorter repeats are right only 0.42-0.65 of the time.
Deciding run: KIND=... or PROOF=... work/run_adaptive.sh all (two loads; table and near-tie verdicts by adapt_table.py). Builds c1-c8 deleted, go9.sh and go10.sh are void.

## 25 Dec 14:56, coordinator, from the step logs adapt2_1/2 (20 texts, 1,260 tokens per arm)
- chat_it_trattoria, adaptive2, MEASURED: 827.5 ms against 748.0 plain. 13 drafts that ended in one row cost 56.4 ms, three verify steps 22.5 ms (against the plain median 11.75). After step 23 the account allowed almost no draft. m25 won its time back late (steps 42-46: 3, 6 and 2 rows, all kept). So the cap works about as built (its reference is the arm's own one-row steps, a little slower than plain), and it is the cap that blocks the late win. A tighter or looser cap is not the lever.
- Time per token, adaptive2, 11.32 ms: drafts that ended in one row 3.14 (251 steps of 15.8 ms), plain-like steps 1.90, verify steps 6.29. Rejected rows 167. Plain arm 12.70.
- Levers, DERIVED: (a) the draft itself, about 3.3 ms (3.16 of it waiting) in 538 of 729 steps = 1.4 ms per token; (b) the second row: 22.9 ms for two rows against 12.5 for one, then only 3 to 4 ms per further row.

## 25 Dec 18:1x, which next step? (split20.py = MEASURED split; sim_levers.cpp/.log = SIMULATED: real loop, 16 recorded texts, 150 tokens, step costs of adapt2; held-out wording not used)
- CORRECTION to 14:56: 3.14 ms per token is the whole cost of the drafted steps that ended in one row. Without the draft they would still be plain steps. Wasted is only their draft time: 0.71 ms per token. All drafts together 1.41 (523 x 3.39 ms). Rejected rows 0.61, Engram 0.14.
- CORRECTION: two rows cost 19.2 ms of target time against 12.1 for one (+7.1); 22.9 includes the draft.
- SIMULATED, prose, ms per token against today (11.57): draft 2.6 ms -0.35; draft 1.8 ms -0.73; draft free -1.70 (upper bound, hiding is refuted); rows 2-5 at -2 ms -0.57, at -4 ms -1.33; early fetch -0.39 to -0.56 (plain -0.39); draft 1.8 + early fetch -1.28.
  The -4 ms for rows 2-5 and the growth of the early-fetch gain beyond two rows are assumptions.
- What the draft waits for: body about 1.05 ms (simulated kernels + exchange), head about 0.42, the full scan of 43,094 rows when the shortlist bound fails (accept: 0.29 on average, up to 1.18, worst in French, Italian, Spanish, Portuguese), the held commit, and at least 0.45 ms nobody has located. Never traced: arm 36 has not run.
- One to six rows by block, MEASURED, 1,200 tokens (mega15e one row, far1.p1200 six rows, different builds): routed experts 2.29 -> 10.13, attention core 1.12 -> 3.91, dense attention 3.20 -> 7.48, sending 0.36 -> 1.58, norms 1.14 -> 2.35, shared 0.82 -> 1.82, gaps 0.26 -> 1.16. No trace of a two-row step exists.
- Long context, SIMULATED from the MEASURED one- and six-row times of clctx (rows 2-5 interpolated, same acceptance ASSUMED): prose drafts against plain +8 % at 1,200, +13 % at 64K, +15 % at 256K, +20 % at 1M; code +44 / +50 / +51 / +59 %.
- Measuring tool: pass() reads /proc/diskstats twice per step (0.116 ms each, MEASURED), also without the step log. Between steps 0.40 ms per step are lost in every arm, so plain is understated more than drafts (12.70 against 13.10 ms per token). To fix before the next speed run.

## 25 Dec 18:2x, bundle (order of the coordinator: a, then c, one bundle of about 1.28 ms per token, SIMULATED)
1. Tool fault, FOUND and repaired. One read of /proc/diskstats: 0.117 ms back to back, 0.233 ms when the core has waited 11 ms as in a step (MEASURED on the CPU, tmp/disk.cpp). Two per step
   = 0.35 ms; one printed step line 0.008. That is the 0.40 ms per step. Now: disk reads per step only with VJ_SPEC_STEP_DISK=1, step lines printed after the clock stops, new line
   "MEASURED SPEC tool" splits every pass (loop / Engram ahead / disk / bookkeeping). Old numbers without it (DERIVED): plain 76.4 -> 78.7, m25 85.4 -> 87.3, adaptive2 86.5 -> 88.3 tok/s.
2. Word choice of the draft (accept's design, sim_c11, never committed there): kernel vj_ds41_dspark_chain_iv_prune_m5 in the head source, module mods/head_v11 (build_head.sh, ROCm 6.4.1 like
   the module in use: the 18 old kernels are the same instructions, sigs.py). The new branch of the exchange is a template, so the old kernel is untouched.
   SIMULATED, recorded prose2, one card: 1,859 -> 221 us (4 failed rows of 5) and 995 -> 198 us (2 of 5). A failed row costs about 440 us, not 235 as accept noted.
   Exactness: the compiled kernel run as three cards in the simulator (sim_chain3.cpp), ten rows, all ranks equal to brute force, old and new; margins of the old kernel are up to 0.024 lower (interval).
   accept's rate of failed rows on three recorded prose texts: 21 % -> 14 %: about 0.45 ms per draft less (DERIVED), 0.2 ms per token. It also explains most of the 0.45 ms nobody could place.
   Switch set_prune, arm 41 = 37 + this; 43 = 36 + this. The count of failed rows is read with every draft.
3. Trace run ready: run_trace1.sh (arms 37,41,36,43; tuning texts prose1-4; draft_tl.py prints the table). Binary c10. DRY and preflight pass.
4. Next: after the trace name the parts for 3.4 -> 1.8 ms; early expert fetch from clprose.

## 25 Dec 18:5x, after drafttrace1 (MEASURED, one pass, exactness run: no speed claim) and the early fetch
- Draft per drafted step: arm 37 3.09 ms -> arm 41 2.47 (four texts). Left in the draft: own_add at most 0.09, chain 0.05, base_approx at most 0.11, u4 tiles 0.06 ms per draft (SIMULATED/ESTIMATE) = 0.10 to 0.15 ms per
  token. 1.8 ms is not realistic, 2.0 to 2.2 is. By the rule of the coordinator the draft is left here.
- Margins of the two arms: 550 rows, 144 equal (both fell back to the full scan), 402 are 0.05 to 0.2 higher (old kernel subtracts the interval width, new one uses the scores), 2 clearly higher (0.33, 0.97: the new test
  certifies only the winner, the true second may be missed). Mean +0.047. It can change the depth of a draft, never a token.
- prose2: token 17 (334 / 67320) was closed as rounding by clprose (0.127 / 0.089). Token 54 (2405 / 47559) is OPEN: earlier margins 0.000025 and 1.41. Needs the replay on the cards: run_bundle1.sh has VJ_SPEC_TIE_CHECK=1.
- Counter "shortlist failed" always read 0 (wrong word), repaired: word 6 behind the five words.
- Misses, regression over 24 texts, plain arm: ms per step = 11.32 + 0.286 x misses, r 0.97, 3.48 misses per step = 1.0 ms.
- EARLY FETCH, built, off by default: core/offload/ram_early.hpp. Card 2 runs the router of layer L+1 on the expert input of layer L (enqueue_rank_shared, router_w_early; own logits area and flag in host memory); the host
  takes its first six per row and fetches the missing ones behind the real misses (after_demand in ffn_flow_m6). ram_cache: up to six guesses per card, drop_guesses cancels wrong ones that have not begun.
  Arms 44 = 41 + fetch, 45 = plain + fetch. Line "MEASURED SPEC early fetch" per text.
- TRAP: 36 ordinary slots per card, the other 200 lie in free context memory and were closed to guesses. With 36 only: -157 us (one row), -452 (two). Opened to guesses (margin 256 tokens, reserve_context waits for a guess
  that still writes): -516 and -1,197 us (SIMULATED, early_sim3.log). One row 1,088 -> 571, two 2,176 -> 980, six 6,618 -> 2,730.
- Full context, only 36 slots left, routes of short texts, SIMULATED (early_sim4.log): waits 7,742 us per one-row step, 4,565 with the early fetch. For the long-context track: the lost slots cost more than 6 ms per step.
- Run: PROOF=draft-bundle-early-fetch work/run_bundle1.sh (plain, 45, 37, 41, 44; prose1-4).
- Proof draft-bundle-early-fetch: PROVE and CPU passed with 1,042 us of credit. Narrow: early fetch 920 booked, 409 credited (overlap was faster in 4 of 9 cases); the word choice launch measured
  539 us per draft (774.5 -> 235.5), the gate's history model credits 633. With 539 it would be 948. No card run of the early fetch yet; nothing of this lane is queued.

## 25 Dec 19:1x, corrections asked by the coordinator
- Word choice: 543 us per draft (same drafts, arms 36/43; texts 98/494/881/648, one pass). 595 = free-running arms with different drafts; 620 included host work and unequal texts. Honest sum 409 + 543 = 952: NOT a pass.
- 7.7 -> 4.6 ms at full context is WITHDRAWN as a forecast for long real text: real_long.py/.log. It held for short texts in other languages with 36 slots. Slots on cards 0/2 by length: 237 at 1K, 226 at 64K, 183 at 256K,
  133 at 512K, 36 at 1M. Real texts of 1,200-2,000 words: 0.8-1.7 RAM experts per step at 256K, 1.5-3.9 at 1M. Other languages: 2.6-7 with 237 slots, 10-64 with 36 (first 64 words only). long12*.log do not count RAM experts.
- Per token (252 tokens of arm 41: 0.46 drafts, 0.54 steps): word choice 0.25 ms (MEASURED wait x drafts), early fetch 0.27 with drafts, 0.28 plain (SIMULATED per miss at the held-out rate of 3.48 misses per step).
- Margin: shortlist rows now use the larger of the seen second and the bound of the rows left out, a lower bound of the true margin. Module mods/head_v12.

## 25 Dec, evening: drafts on real long text (tool ready, NOT run on the cards)
- Kept state (clctx): windows of 40 layers, compressor remainders, global KV and index keys. NO rows for the draft model (READ, core/ds41_iq1m_speed_fill.hpp). The draft looks back 128 committed words (READ, ds41_dspark_body.hpp run()). So every arm reads >= 128 following words in six-row steps (gives the rows, warms the RAM cache alike), then the bits of the first reading are put back. The drafter refuses to draft earlier.
- run_long1.sh (build c11, modules mod/m17u = m17 + union_order from clctx u1): m12k_on = n12k + the 1,536 words that follow in the same man text; places 12,480 and 12,864; arms plain, 37, 41, 44, 45. "MEASURED SPEC counts" = rows, accepted, RAM experts, wait per step and per word, also by rows.
- unionorder on in all arms. Steps of 2 to 6 rows all go through the union (flow_m6.hpp: only one row reads the selection directly), so the switch covers two rows too. One row and several rows still add in another order: differences between plain and drafts can remain. (That they are the same in every run was an INFERENCE and is WRONG, see "the changed word" below.)
- Prose p12k: sentences of three public arXiv papers on this PC (tables and formulas removed), one hidden note. Needs about three reading calls: read_prose.sh. Not a held-out text.
- Limit: a kept state brings no expert cache; it is warm only from the 192 or 576 words read again, so RAM experts at the first place are an upper estimate.

## 25 Dec 19:1x: long_m12k stopped at arm 44, cause and check
- Cause (READ, reproduced on the CPU): router file loaded on cards 0 and 1, early router on card 2; state file (switch routerx) the same. run_bundle1.sh with c10 would have stopped too.
- MEASURED before the stop, one pass, place 12,480, no speed claim: plain 76.0, arm 37 87.4, arm 41 87.2 tokens/s; RAM experts per step 0.60 / 1.11 / 1.06, wait 177 / 334 / 261 us.
- Build c12: kFileCards (file -> cards) asked by loader and check, spec_launches (arm, rows, card, kernel), checked in the dry run and on the loaded kernels before the first arm. preflight_lines.py = lines proposed for preflight.py.
- Limit: spec_launches is written by hand. The test compares it with all kernel names of ds41_iq1m_flow_m6.hpp and the draft files, and with the real launches of the early router; card numbers of other launches come from reading.

## 25 Dec, night: the changed word of arm 45 (long3_m12k, answer word 120: plain 1341, arm 45 223)
- PLAIN ITSELF DID NOT REPEAT between two program runs (DERIVED from the step logs; fingerprint = Engram bytes read per step). long_m12k (c11) and long3_m12k (c12): the plain arms agree up to step 119 and differ from
  step 120. Arm 45 of long3 has the series of the plain arm of long_m12k in 191 of 191 steps. So 223 fits what plain chose without any early fetch. Word ids are not logged, so this is a fingerprint, not a proof of the words.
- RAM expert counts of the two plain arms differ already at step 29 (0 / 1). Cause of the rare difference: NOT FOUND. Candidates: first reading differs between program runs; order of card-to-card writes and flags; restored
  state against state on the card. Not excluded for the early fetch either: a rare fault there would look the same in one single run.
- The replay lumped plain A, plain B and the arm in one verdict and never armed the early fetch. Now: tools/iq_spec_replay.hpp, line MEASURED SPEC-REPLAY names the side that left its words. Arm 46 = plain again.
  VJ_SPEC_FULL_LOGITS=1: checksum of every logit row of the timed steps, line MEASURED SPEC-BITS. test_spec_replay_sides.
- Slot life of the early fetch: READ, no fault found. test_ram_early now also runs with 48 and 36 slots (36 = every slot in use) and reads the bytes of everything reported ready. run_slot_mutants.sh puts four faults into
  copies of ram_cache.hpp (ready before the last byte, no wait, slot given away while read, older copy still writing): the test fails on all four and passes on the real file.
- Found on the way, speed not values: a guess that had arrived stayed "pending" until the next poll, and its layer took the path of a miss. Fixed (drop_guesses polls first). The new test fails on ab9bbba1 for this reason only.
- Early router flag: exact epoch instead of "reached" (an old or foreign value could at worst give wrong guesses, never a wrong expert).

## Early fetch: why nothing plain on the man pages
- MEASURED long3: 0.62 RAM experts per word, wait 163 -> 135 us per word (28 saved), step without Engram 12.42 -> 12.59 ms. The 0.28 ms were SIMULATED at 3.48 misses per step. OUT of run_bundle1.sh.
- early_text.log (SIMULATED per text, 12 texts): 104 us saved per RAM expert with one row, 121 with two; 270 us of added work (upper bound) are paid from 2.6 / 2.2 RAM experts per step. The man pages gave 45 us per RAM expert.
- p12k has no recorded routes; the relation above is all that can be said until a run with ROUTES=1.

## Adaptive draft length (sim_len_*.log, len20.log)
- 16 recorded texts, 62 half/half splits, SIMULATED, tok/s against today's rule on the TEST half: refit +0.08 / -0.10, other edges -0.52 / +0.07, both -0.51 / +0.05, table -0.83 / -1.66 (draft 2,470 / 3,390 us). No gain.
- 20 held-out texts: step logs only, no confidences. Rules that only shorten: 0.0 tok/s (DERIVED). Longer drafts cannot be judged from them. Today's rule stays.
- Third part of 0.2 ms: none found.

## Other choice of the 12,615 resident experts (place_half.log, place_half2.log; SIMULATED counts, one row, 236 slots; same number per layer, same bytes)
- Today's file was fitted on six texts and is best there (0.51 RAM experts per word). 37 other recorded texts, half/half: 300 swaps bring short prose -1.52, short English prose and chat -1.29, other short texts -0.63 per word;
  long texts +0.09 (worst +0.15), the old six +0.12. A whole new file: short prose -2.24, but long +0.40 and the old six +0.57.
- Limit: the short texts have 64 words, 48 counted, so part of their RAM experts is the cold cache. No gain is shown for long texts, and p12k is long prose without recorded routes.

## 25 Dec 21:00: the odd plain arm of long3_m12k, and the hunt (commit 33ef1962, build c14)
- MEASURED by the coordinator (long4_m12k, c13): plain, plain again and arm 45 bit-equal in 191 of 191 steps. The early fetch is cleared for this case. My line above that a rare fault there is not excluded stands only in general.
- first_diff.py: long3 plain against long4 plain and long_m12k plain. RAM experts per step differ first at step 30 (1 instead of 0, wait 247 us), then 51, 61, 62, 116; Engram bytes (words) from step 121. Step times 25 to 35 and 115 to
  125 show nothing odd (12.3 to 13.0 ms). The words stay equal for 120 steps, so the error is small at first, and it never heals.
- The count shows only route changes that hit an expert outside the cards, so the first wrong value may lie well before step 30, also in the reading (INFERENCE).
- Diff c11..c12: kernel files state and bf16_m6 also loaded on card 2, module table and dry run. c12..c13: exact early flag, poll in drop_guesses, replay and checks. No launch, kernel or argument of a plain step changed.
  Not equal between the runs: long4 ran with whole logits (VJ_SPEC_FULL_LOGITS=1), long3 with the argmax on the cards.
- What only a first arm does (READ, LongPlace::enter): it goes on from what the reading left ON THE CARDS. Every later arm gets the host copy of pass 1 back on all cards. In long3 all later arms were right, so that host copy was right.
- MAIN SUSPECT (INFERENCE, no evidence yet): card 0 writes the 512 index picks and the new K/V row and index key into HOST memory and the flag into ITS OWN card memory; cards 1 and 2 see the flag and read host memory. Two different
  targets, the cards hang on two root complexes (00: and 40:). If the read ever overtakes the write, one card keeps an old row for good: small, lasting, gone after the state is put back. Files: flow_m6.hpp 1000 and 1419, kfd_backend.cpp 2998-3020.
- Ruled out or unlikely: RAS counters of all three cards 0 after the last card reset at 19:38, before long3 at 20:00. Order of adding experts: fixed by expert id (READ). Faulty expert in main memory: would have hit the later arms too.
  Slot reuse: test_ram_early and its mutants. Memory of the PC itself reports no errors (no EDAC), so that stays open.
- Hunt: run_hunt1.sh, src/tools/iq_spec_hunt.hpp. Limit: one lowest bit of one input value can stay unseen (test: not seen).

## 25 Dec 21:20: placement with the recorded routes of p12k (place_p12k.py/.log), SIMULATED
- Check: 3.35 RAM experts per word simulated, 3.39 MEASURED. p12k never in the fit, 8 halves of the 37 other texts: 100 swaps +0.19, 300 +0.70, 1,000 +2.17 RAM experts per word: WORSE in every half.
- With p12k's first half in the fit, second half tested: -0.08 / -0.30 / -0.67. Same text, so only an upper hint. Today's placement file stays; my "300 swaps" hint above does not hold for long prose.

## 25 Dec: flags and data in different memories; switch flagbeside (bit 60, off); hunt 2 (build c15)
- READ on the launch list of the real engine (tests/test_iq_step_list.cpp, tests/path_check.py; plain step, one row): 358 of 636 hand-overs (position 12,498) and 374 of 654 (12,499) have data and flag in different memories; six rows 992 of 1,972.
- E, no rule at all: layers 1 and 14, expert sums (20,484 B) and Engram parts (102,400 B) of cards 1 and 2 into card 0's memory; the only signal is their "done" in main memory, then the host starts card 0.
- A (512 picks, 8 layers), B (new row 288 B + key 68 B, 4 layers), D (host reads of card 0's data behind card 1's flag): ordered only if the read answer may not overtake writes, i.e. Relaxed Ordering clear in the request and kept across the two dies. Not known for these cards.
- C (state_prepare, post_y into cards 1 and 2, flag in card 0): same condition, plus the write buffer (HDP) of the receiving card. Not touched by the switch: one flag address in the fused kernels.
- flagbeside closes E, A, B and the host reads except the 4 B fault word: left 280 / 280 / 680, all C (240, 640) or the fault word (40). order_check, lost_check, same_math pass. 4 launches more per step (2,095 -> 2,099): DERIVED 4 x 3.1 us + 24 flag writes or polls, 10 to 40 us per step.
- Must-fail: test_iq_p2p_chain_m6 holds card 0's writes into main memory back: old wait goes on with the old row, new wait does not. path_check --selftest.
- No evidence that this caused long3's odd arm. Stall in that arm: step 13, 27.5 ms instead of 12.4, 17 steps before the first visible difference (step 30). Another arm had 27.1 ms at step 78 and stayed right.
- Hunt 1: 11.3 s per pass = 7 to 8.5 s rests + 3.8 s work. Hunt 2: reading only in every tenth pass, stops of 15 ms at 200 places, half with flagbeside, arms of long3. All 200 stops proven on the stand-in device.

## 25 Dec 22:30: flagbeside was wrong at layer 13 (hunt2), corrected; switch flagpeer (bit 61, off); module m18pf, build c16
- MEASURED hunt2_m12k: 27 passes without the switch equal, 22 of 22 with it differ in step 1, layer 13 window. Cause (READ, reproduced on the CPU): PrefillEngine::step keeps layer 13's row in new_win_buf until it is recorded; with flagbeside
  drain_pending_nw is called between (no longer before) and read layer 12's row into the same buffer. The ring got layer 12's row for layer 13: a real wrong value, from step 2 on in everything. Not the probe, not the four extra launches.
- Why the checks missed it: order_check, lost_check, path_check and same_math look at launches and at shared or card memory. This was a private buffer of the host, and the stand-in cards answered zeros for every row.
- Correction: drain_pending_nw has a buffer of its own. Test: VJ_ROWS=1 of test_iq_step_list (another value in every window row; work/rows.sh): engine of 0154f9f8 fails in 6 of 6 cases with the switch, passes in 6 of 6 without; now 12 of 12 pass.
- flagpeer: state_prepare and post_y_m6 with two more flag addresses, behind the rows in the memory of each reading card. Lists: with both switches only the 40 reads of the 4 B fault word are left.
- Late test (test_iq_p2p_chain_m6): picks, queries, y, expert sums, Engram part; old flag goes on with old data, new one waits.

## 25 Dec 23:00: flag work closed at 98e68190; new area: routed experts, 2 to 6 rows
- pf_probe (private simulator copy work/tmp/simcopy, one more instruction: v_cmp_class_f64; shared simulator unchanged): SIMULATED PASS, 58 checks, layers 7 and 21, 1 to 6 rows: post_y_m6_pf and state_prepare_pf write the same bits as today's kernels, flags right, no flag when a row of prepare is missing. Times equal within 0.25 us (post_y 7.38 / 7.31 us at six rows, prepare 4.62 / 4.64).
- My earlier pf_probe runs were wrong: 256 / 512 times too many groups (hipModuleLaunchKernel takes groups, not threads). The 90 / 60 / 31 us and the "FAIL prepare" lines come from that and count for nothing.
- Relaxed ordering of the flag write: not found in any source. HDP: card-to-card pushes are read without an HDP flush (READ). Flags beside the data are safer, not proven safe. Safe form: read one word back from each written memory before the flag; ESTIMATE 0.16-0.32 ms per step; not built.
- Prompt tile already reads back (landed()). Draft model: flag and payload both in the reading card's memory. Lists by reading only.
- Open: hunt 3 on the cards; long3's odd pass never repeated (27 equal passes).
- Routes p12k (MEASURED, consecutive real words, 40 layers): different experts per layer at 2/3/4/5/6 rows 10.2/13.8/17.2/20.3/23.3; rows per expert 1.18/1.30/1.40/1.48/1.55; experts with one row 82/76/73/71/69 %. Rejected draft rows are not in the logs.
- gu_m6_iq1s unpacks once per expert (243 us x 13). gu_flat_q1_0 unpacks per expert and row (77 us x 19). Flat IQ1_S: MEASURED 268.5 us in layer 9, not 89, and other bits: not the way.
- gurows (bit 32), gurowsq1 (33), downtyped (43) exist, were exact on the cards in mega16-p1200, never timed. gurows does not fire with one expert order (drafts); its one-row path has gu_row1's sum order.
- Design: gu_rows variant with one-row experts on the shared<1> path = bits of today's gu_m6; open all three for 2 to 5 rows. Forecast whole passes at 3 and 6 rows first, stop under 1 ms.

## 26 Dec 00:10, routed experts at 2 to 6 rows (0790bf23 switch, 08b3e8cd proof; nothing on a card)
- New kernel vj_ds41_iq1m_gu_deal, switch gudeal (bit 62, off): IQ1_S gate/up of all experts in one launch, bits of today's gu_m6. downtyped (43) now also for 2 to 5 rows (needs VJ_IQ_M25_FAST=1), gurowsq1 (33) for 5 and 6.
- SIMULATED, whole pass on every real group of consecutive words (work/gu/pass.py): all three together 320 / 563 / 858 / 1,247 / 1,287 us at 2 / 3 / 4 / 5 / 6 rows. Real row mix (9/20/12/8/4 of 53): 746 us per pass, 425 us per step over 93.
  Six rows reach 1 ms, three rows do not. The gate credits 1,236 us at six rows.
- One-row experts through gu_row1: 218 / 153 / 206 / 201 / 208 us as two launches, less than gudeal everywhere, and other bits in the one-row experts. One launch in that order (old gurows, all experts) wins only at six rows (767 against 487 us).
- Plain shared<1> with four pieces: as fast as the one-row path at 2 rows, slower from 3 (it fetches each block four times).
- Card probe: work/b/c17/card_probe, one program for gate/up, Down and Q1_0. m19gd had a SHA256SUMS in a wrong format (preflight refused); renewed with sizes.
- Left out: layer 9 (gu_flat_iq1s, other sum order), layers 36 and 39 (gate IQ2_XS, no row kernel), down_m6_iq1s in layers 23, 31, 32 at one row.

## 26 Dec 01:05, a second look for 254 us per pass over the draft mix: Down (d46a364b; nothing on a card)
- New kernel vj_ds41_iq1m_down_toks, switch downtoks (bit 53, off, needs downrows): two to six rows, row after row on one set of tables, code of down_row1. Same bits as down_m6. Time does not depend on the number of experts.
- SIMULATED IQ1_S, middle route, 2/3/4/5/6 rows: down_m6 56/78/98/117/138, down_rows 51/64/72/87/94, down_toks 31/44/58/72/85 us.
- Over the mix, against down_rows (work/gu/pass2.py, .log): 548 us per pass as simulated; 424 if the card adds the gap of the one-row kernel per launch (+3.6 / 2.6 / 5.3 us); 226 if it is a factor (1.205 / 1.15 / 1.255) and the kernel then runs only at 2 to 4 rows (needs a row limit in the engine, not built).
- The gap is known: LEARNED.tsv, clmega, one-row Down 32.5 -> 20.8 us MEASURED against 17.27 forecast. Cause unknown; NOT ds_read_b128, the simulator charges its real addresses.
- Down rows at 2 to 5 rows instead of down_m6 (IQ1_S) is another 454 us over the mix (SIMULATED) and only needs VJ_IQ_M25_FAST=1; it was not in the 746 us of the first bundle. MEASURED by accept (held20, whole passes, everything that switch does): -0.31 / -0.53 / -0.89 / -1.16 ms at 2 / 3 / 4 / 5 rows = 629 us per pass over the mix (DERIVED).
- Smaller: gate/up IQ2_XS in layers 36 and 39 about 83 us, layer 9 about 35 us (ESTIMATE, mix), down_m6_iq1s at one row 39 us per step (no part of passes with 2 to 6 rows).
- A row with fewer than six experts on the card (RAM miss in the split form) or another width keeps the old kernels. With one expert order all experts stand in one group.
- Partly written lines: gu_deal and gu_split write whole 64-byte lines to card memory (READ), nothing to repair.
- Tests: test_iq_m6_step (20,000 random routings), test_iq_prefill_flow_m6 (2, 3, 4, 6 rows), lists18.log order, lost, bounds PASS. The first flow test failed only because the stand-in had no down_part address and no one expert order.

## 26 Dec 03:00, gudeal2 on card 0 (one kernel at a time), bundle over 1 ms on the mix; draft lane merged
- MEASURED, all bits equal. DERIVED from it (work/gu/pass4.py): 1,069 us per pass over the mix; gate/up IQ1_S 392, typed Down m6 -> rows 269, down_toks 393, Q1_0 15. Per row count 858/996/1,114/1,335/1,244. Baseline VJ_IQ_M25_FAST=1.
- That switch itself, Down IQ1_S m6 -> rows at 2 to 5 rows: 438 us over the mix, not counted.
- Simulator d6476e8ccf61 changed these kernels by about 1 us at most; down_row1 forecast unchanged (17.27), so its gap has another cause.
- down_toks IQ2_XS is slower than down_rows at 5 and 6 rows (3 and 12 us); a limit would bring 2 us over the mix, not built. gu_deal loses 4 us with 18 experts at six rows.
- downtoks is bit 36. Merge c53db64a: clprefill 288ca59e + gudeal + downtoks, build c19, modules m21, lists19-*.log. The six-row list with csarows at 600,000 words was cut off by the 110 s limit once and passed alone (lists19-600000-six.log).
- longchain is not in the launch lists: this recorder has no rule for vj_ds41_iq1m_long_sel.

## 26 Dec, whole1 prepared, REFUSED by the gate (nothing queued)
- work/whole1.sh (c19, m21, 1,200 words, 1 to 6 rows, 24 pairs ABBA, base csarows + dense p8 + VJ_IQ_M25_FAST=1), reader whole1_read.py (rule fixed before the run, self-test passes). Dry run, program check and fault gate pass.
- Launch lists with dense p8 stored once: lists20-1200/12498/1040000.log, one to six rows, order, lost, bounds PASS. At 1,040,000 also with longchain, idxbatch, both index splits. One row: both arms launch the same kernels in the same order.
- Refusal: iq1-down-toks alone, with the MEASURED 3.6 us per layer at six rows, gains 15.6 us per token, below the model error of 25.3. The earlier pass rested on the simulated 9.4. Claim not raised, proof not taken out of the run. Decision with the coordinator.

## 26 Dec: run time of the draft itself (dtable.py = every launch on each card; dbound.py/.log = table and bound). No kernel built
- One draft = 2,050 us wait (MEASURED, prose1.log): 68 launches per card, sum 1,907 us on card 0 (MEASURED, drafttrace1, mean of 48 drafts, completion signal on each launch) + 143 commit of the kept rows, submit, wake-up (DERIVED).
- Groups on card 0: matrices 962 us (read limit 589, experts alone 343 of 299), six exchanges 290 (wire of the x8 link 179), word chain 238, launches without a matrix the rest.
- Bound with EVERY launch at its limit (842 GB/s, 4.2 us per launch without a matrix, exchange at 6.85 GB/s): 1,036 us left = 1,014 us gain (1,103 with only 10 different experts per layer; the real number is not recorded). Fused without any cost for the small launches: 1,275 to 1,365.
- Within reach about 0.55 ms (ESTIMATE): matrices at 70 % of the read limit 205, exchanges at the 1.2 x wire time of the main model 75, expert choice 30 -> 8 us per layer 66, chain about 100, hc launches joined 50, commit beside layer 0 at most 47, norm/quant 20. Seven rebuilds, none above 0.21 ms.

## 26 Dec: whole1 (MEASURED, three cards, 1,200 words, base csarows + p8 + M25_FAST, commit c53db64a, build c19, modules m21; proof iq1-experts-joint)
- 806 / 816 / 998 / 1,334 / 1,026 us per pass at 2 to 6 rows, mix 949 (891 to 994), bits equal, all rules hold. Below 1 ms over the mix. 89 % of the one-card sum 1,069.
- One row -118 us with the same kernels (5 of 24 pairs faster): OPEN. Not measured at 256K and 1M.

## 26 Dec: facts for a decision on training the draft model (need_accept.py/.log; nothing started, no card run)
- 12.5K words with today's RAM waits after whole1: every draft word right = 152 tok/s at most; 120 needs 3.7 words per step, 150 needs 5.9, 170 is out of reach. Best case (1,200 words, no RAM wait): 2.9 / 4.5 / 5.4 (DERIVED, six recorded prose texts).
- Old checkpoints: captured with the retired pruned pack (44 of 128 experts), no trained result on the 117K corpus. The only finished fit (W26, 30 steps, 10 texts): six held-out places 0 5 3 5 3 5 before and after = no gain.
- No loss from IQ1_S or from the 3/4-bit draft pack visible beyond 0.06 words per step (prose 2.62 original, 2.56 as packed, CPU).

## 26 Dec: prose2, other word at 46 (place 12,672), CPU part. Tool and run belong to clprefill (branch iq1m/clprefill-control, draft3); my wishes are in clprefill/work/INBOX.md
- READ (prose2.log): word 46 = row 4 of a 4-row step from word 42, all kept, 13 RAM experts, the same step in all four timed draft passes. Layouts differ only before it.
- DERIVED: every kind of step (rows, kept, even/odd start) of the new arm before 46 also occurs in the steps that SPEC-NEWBITS repeated bit-equal with both switch sets (191 of 191 rows at both places, rejected rows and RAM misses included).
- jumplists.sh/.log: the 13 steps from word 22 on at their real positions, both switch sets, build draft2: order, lost, bounds PASS in all 26. LIMIT: routes and RAM misses of the recorder are made up, not those of the log.
- READ (prefill_rollback.hpp): window rows of rejected words are never committed; compressor remainder, picks, cursor and history go back to the last kept row. MEASURED earlier: one row after an undone six-row step = one row, bit for bit (rep-prose2 25 of 25).
- MEASURED on 24 Dec with the OLD kernels (rep2, code1full, 144 words): six rows against one row relL2 median 0.015, p90 0.046, max 0.285; the same one-row steps twice with another expert sum order max 0.199. With one expert order (as in the drafts) max 0.139. prose1, 25 words: max 0.047 to 0.053.
- Likely (INFERENCE, not proven): ordinary rounding of another row layout at a sensitive word. Decides: the new arm's own steps with today's switches.

## 26 Dec: waits for RAM experts at 1M, memory and slots (slots1m.py, slots1m_steps.py, slots1m_mix.py, slots1m_user.py + .log; nothing built, no card run)
- Card 0/2 with the draft, 1M: 131.8 MB free under the limit after the index split (DERIVED). K/V and keys are planned for 1M at every length (933 MB) and lent as slots until used.
- Every slot is as big as the largest expert (4.55 MB, layer 39); 53 % of the RAM experts need 2.50 or less. The Cache already handles several sizes; the image and VJ_IQ_CACHE_SLOTS know one. 36 full slots must stay (six rows in one layer).
- SIMULATED with the real draft steps, check at 235 slots 7.37 against 7.76 MEASURED experts per step.

## 26 Dec: slots1m, 36 against 64 slots per card at 1,047,744 (prepared, not run)
- Branch iq1m/clrace3-slots 09766ced on faad65d4 (clprefill's repair of the start is in the scripts: VJ_FLOW_OPT=0x20005f5b5ffa). Worktree, build s2, start check, state far/m1m: /srv/dev-bulk/builds/ds41-iq1m-clrace3. s2/mod points to clprefill's draft4/mod: do not delete that folder.
- Cache::restart(n): first n ordinary slots per card usable, all contents forgotten, copies under way waited for, refused with an open lease; then slot by slot like a fresh cache of n slots. VJ_SPEC_SLOTS / VJ_SPEC_LAST_SLOTS, off when empty.
- slots1m.sh (--cpu or NAME ROUTE), slots1m_read.py (rules fixed before the run, test), slots1m_cpu.log, slots_mutants.sh (11 of 11 caught), slots1m_run.py (forecast 30.33 -> 19.99 RAM experts per step, 1.82 to 2.47 ms).
- 64 slots leave 2,467,584 bytes under 31.5 GiB, 65 are refused. True use is unknown until SPEC-MEMORY of the run.
- m1m = front n20k repeated, tail n12k (man pages): no recorded routes, so no forecast; reported, not judged. The four long texts have no state that was really read.
- Loop cycle 5: MEASURE to CPU done, next CARD slots1m. Gate leaves 1,166 of 1,820 us.
- Not covered on the CPU: the whole arm loop of the tool with slots (compiled, its parts tested), and logits with other slots on the cards.
- 26 Dec: audit of iq1m/clctx-ship d9ee26a2 for the coordinator: AUDIT.md (first PASS, corrected to FAIL: P0, VJ_SPEC_OPT_M6 not read, see below; ten P2), scripts in audit_ship/.
- 26 Dec: slots1m (62.1 to 65.5 tok/s, kept) ran its 2 to 6 row steps WITHOUT the long switches: open_target() never read VJ_SPEC_OPT_M6 once VJ_SPEC_OPT_M1 parsed. Repair 774ffb4f, start check and recorder 8d3a5b8a (iq1m/clrace3-slots). masks_test.sh: old line fails, repair passes; masks_lists.sh/.log: 42 lists (36 repaired, 6 old), order, lost, bounds PASS. Build s3, start check start3/, launcher slots1m_s3.sh (dry run ok, not run on cards). All earlier draft runs with OPT_M6 other than VJ_FLOW_OPT are affected.
- Slot forecast with the right steps: slots1m_right.py/.log. 36 to 64 slots 1.1 ms (steps as run) to 2.5 ms (steps of prose2) per step; 172 more slots at most 1.7 to 2.9 ms beyond 64.

## 26 Dec: slots1mb (kept) and more slots (closed by rule, nothing built)
- slots1mb, build s3: p1m plain 56.8, 36 slots 77.8, 64 slots 87.6 tok/s; 2.22 ms per step at equal mix. Loop cycle 5 closed.
- JUMP as it is, limit unchanged (0.15): third pass (64 slots) against the first (36), word 100, words 7366 and 6741, gap 0.1578 in the reference row, 0.0730 in the other; steps up to there cut differently. The other pairs of p1m: 160 and 82, both NEAR TIE.
  Against plain every pass first differs at word 16 (660 / 59275), NEAR TIE, gap 0.1033. The steps' own check is bit-equal, 191 of 191 rows with 36 and with 64 slots.
- Memory beside the big block, all nine readings: 109.8 to 130.5 MB of 900 booked (index split inside, although the dry run books it once more). Card 0 grew by 11.4 MB during the run.
  A reserve of 192 MiB (201 MB: largest reading + 71 MB, six times that growth) gives 220 slots; 256 MiB 206; none 236. Basis is two runs of the draft tool with one switch set.
- slots_auto.py/.log: 64 to 220 slots saves 2.15 to 2.64 ms per step on p1m. Man pages: whole wait 1.02 ms at 64 slots, no recorded routes. slots_host.py/.cpp/.log: Cache takes 38 us per step with 64, 30 with 220 slots (three shards, copies free).
- Joined program (slots_joined.py/.log on clctx's numbers): 56 slots now; private tile memory +102, Engram copies +28 = 186 while writing, 2.5 to 3.1 ms per step at 1M against 56. Given once past 16,384 words, where the tiles refuse anyway.

## 26 Dec: slots-auto-1m, 64 against 221 slots (ready, not run)
- RULE CHANGED BY THE COORDINATOR before any card run: prose (p1m) decides, at least 1 ms per step and both pairs positive; the man pages must not lose more than 0.2 ms per step. Why: the goal is prose, slots-1m had judged p1m alone, and the man pages wait only 1.02 ms per step in all. Cycle 6 reopened after its DROP.
- 02874e75 (iq1m/clrace3-slots), build s4, start check start4/. VJ_IQ_CACHE_SLOTS=auto, only --spec with VJ_SPEC_DRAFT_BYTES: reserve 192 MiB beside the big block, index split inside. A number wins and is booked with 900 MB as before (at most 64 here). Default 36.
- The tool finds 221, not the 220 of slots_auto.py: the old block was rounded up. Nothing is left over above the reserve: with 130.5 MB beside the block 70.8 MB stay free, the limit is 67.1 MB (64 MiB). Margin 3.7 MB.
- slots_auto.sh prose|man (two runs: with 3 passes the man pages had already run out of time in slots1mb), slots_auto_read.py (test), slots_auto_cpu.log (five refusals). Proof slots-auto-1m on iq1m/clrace3 claims 2,040 us because the gate model holds 2,041 in that block.
- "From 100 on" = answer words: a pass has only 80 to 92 steps.
- Changed before the run (coordinator: 3.7 MB of margin too thin): reserve 200 MiB, 38df88c8, build s5, start check start5/. 219 slots, about 80 MB expected free, limit unchanged at 64 MiB. Forecast for 219 slots 2.14 to 2.63 ms (slots_auto_219.log). Reader, arms, proof adapted.
- slotsauto1 (219 slots, rc=1): nothing measured. The runtime (check_runtime_devices) keeps 1 GiB, the mailboxes and what the driver holds beside the big block. fa0bfb68, build s6, start6/: the tool asks the same function before the cards, slots_auto.sh runs the dry run before it submits, auto keeps both limits = 132 slots. Forecast 1.39 to 1.72 ms (slots_auto_132.log).
- Proof dd94ff55 claims the low end, 1,390 us: the gate leaves 891 and asks 1,000, so it REFUSES. The PROVE/CPU lines of cycle 6 in LOOP.tsv belong to the 221-slot proof. Not claimed higher to get through. Two slot sizes in the same memory: slots_two.py/.log, nothing built.
- Joined program: lent tile memory lies outside the big block and is not checked there, so 186 slots while writing stay (DERIVED); its own block with 56 slots is smaller than the one with 64 that ran.

## 2026-12-26 two sizes of slots (slots-two-1m)
- Commits 1a69ca44 (VJ_IQ_CACHE_SPLIT=FULL:BYTES) and 19f52766 (demand takes over the oldest early copy that is large enough; the old line answered busy, test 4 of test_ram_two_sizes fails on it). Build s7 + start7 from 19f52766. Default unchanged.
- Split 64 full + 124 of 2,498,560 bytes under both limits (auto = 188). SIMULATED (split_sim.cpp, real Cache, three cards; split_read.log, split_forecast.log): p12k 1.93 to 2.36 ms per draft step against 64 full; four long texts 0.03 to 0.89.
- NO recorded routes for the man pages; the four long texts (short context) stand in. Of 187 splits tried 42 are worse than 64 full for at least one text (p12k down to -3.00 ms).
- Most RAM experts in one layer of a recorded six-row step: 7, all 7 with a part above 2,498,560 bytes on one card. Most possible: 36. Tiled reading holds two groups of 18. With all full slots leased a fetch answers busy and the step ends with an error (READ); not reachable with 36 or more full ones.
- Joined program, memory of 56 full: 36 full + 37 of 2,396,160 bytes saves 0.67 ms on p12k, 0.03 to 0.12 on the long texts (SIMULATED), too little alone for a proof.
- Proof f5d2b3a5 on iq1m/clrace3: claim 1,930 us, gate leaves 1,237. Loop cycle 6: DROP, RANK, LOOKUP, PROVE, CPU done, next CARD. PROVE and CPU ran before 19f52766; the calculation does not depend on it, all CPU tests and dry runs were repeated after it.

## 2026-12-26 06:00 noise budget and split of one mean draft step (CPU only; noise.py/.log, stepsplit.py/.log, hotslots.py/.log, hotslots_own.py/.log)
- slotstwo1 MEASURED: KEPT, 2.33 ms per step at the same mix. slotstwo1m was REFUSED by the gate at first (3 finished runs of this lane within the hour), no log then.
- Words per step scatter 7.5 % (sd) between passes at one place, whole range 1.99 to 2.39 on p1m. ms per word: 4.4 to 5.1 % per pass of 191 words. +5 % on free text needs 2,350 to 3,120 words per arm = 12 to 16 different places; +10 % four. With the SAME text forced on both arms the difference of a pair scatters 2.7 %: 3 pairs.
- VJ_SPEC_LONG_END is a time in seconds, not words. At 1,047,744 only 832 words are left to the end of the context.
- Mean step: 23.40 ms at 1,047,744 (2.16 words), 23.06 at 12,480 (2.20). Gap above the floor, ms (1M / 12K): gate/up + Down together 2.78 / 2.78, RAM waits 1.92 / 1.87, attention matrices 1.35 / 1.39, attention core 1.31 / 1.26, copies and pushes 1.16 / 0.80, posts and state 1.08 / 1.00, index 1.00 / 0.10, draft model 1.01.
- 170 tok/s at these words per step = 12.7 ms per step at 1M: 79 % of ALL gaps closed at once.
- RAM waits at 188 slots: first uses are 2.4 of 8.5 per step (SIMULATED), the rest repeats. Fewer fixed experts for more slots: refuted again (p12k 8.86 -> 8.92 and worse; best other text -0.5). Chosen by the text's own read part: 8.86 -> 7.47 on p12k, -0.5 to +0.1 elsewhere = about 0.3 ms.

## 2026-12-26 06:16 slotstwo1m (MEASURED, 1,047,744, man pages): KEPT, cycle 6 closed
- 0.35 ms per step saved at the same mix (pairs 0.39, 0.31), RAM experts 4.1 -> 2.5, wait 1.10 -> 0.63 ms. Writing equal: 98.4 (64) against 98.1 tok/s (188). Bits equal on 191 of 191 steps of both arms. Lowest free 478 MB.
- One s188 pass has another word at 136, gap 0.163 = JUMP (limit unchanged); the other s188 pass is 192 of 192 equal. Cause open.
- LEARN: prose decides, forecast 2,130 us, slotstwo1 measured 2,330.

## 2026-12-26 routed experts at 2 to 6 rows, split of the 2.78 ms by cause (CPU only; gu/causes.py/.log, gu/idle.py, gu/abl.sh, expert_launches.log)
- Per mean step at 1M, us, one card, launches in a row: gap 2,800, of it one row 495, two to six rows 2,306. Launch times MEASURED, scaled to today's kernels; busy shares SIMULATED (d6476e8ccf61); split DERIVED.
- Units not full (stalls, waves without work, start) 1,108 | decoding and extra arithmetic 838 | formats or row counts not split because no simulation of today's kernel (gate/up at one row, IQ2_XS gate/up, IQ2_XXS and Q1_0 Down) 710 | shared weights decoded again in Down 144.
- Not in the gap: idle time between launches 0 (stamps abut), gate/up to Down has no transfer (same card), slowest card over the mean of the cards 39 us. 88.7 launches at 3.1 us = 275 us are inside the floor.
- One cost switched off (SIM_PAR, middle routes 2/4/6 rows): gu_deal 78/122/188 us; free card memory 73/114/163; free arithmetic 73/120/not run. down_toks 31/58/85; free memory 28/51/74; free arithmetic 30/54/not run. Local memory is the wall. Latency, wave start and memory+arithmetic together were stopped, not run.
- Bounds A 144, B 652, C 184, together 980; limit 1,512. After the gate (0.641 = 1,237/1,930) 92, 418, 118, 628, 969. Bar 1,000. None built or simulated as a kernel: the bounds already fail.
- Weak spots: busy shares come from the simulator, which is up to 17 % (gu_deal) and 20 % (down_toks IQ2_XS) too fast; Q1_0 at 2 to 4 rows uses the share of gu_flat at 5 and 6.
- 26 Dec audit of clctx-chat 3c51e9c6 (chat2): both repairs proven against the old line; chat2 rc=1, rule 2 (draft rows 18 % apart, limit 5 %) unexplained: FAIL until explained. AUDIT.md, scripts work/audit_chat/.
- 26 Dec chat3 recalculated: ORDINARY (b1 alone UNDECIDED), P1 of clctx-chat answered, PASS. clctx-chat4 279db52d: PASS; old limit 5e-02 still in the start check, test has no two chats in one program. AUDIT.md.

## 26 Dec: audit of iq1m/merge-dec1 231dd77c: FAIL for one line
- --chat with VJ_IQ_CACHE_SLOTS=auto is accepted and books 200 MiB instead of 938 MB (is_spec is also true for --chat). One-line repair tried in a copy. All else holds; AUDIT.md, scripts work/audit_dec1/.

## 26 Dec: audit of iq1m/merge-dec2 ed3ee580: FAIL
- chat+auto repaired, defaults right. Open: VERIFY_FLOW, CODE_BOTH, PLANAR not refused before the cards; repeat() ignores the decode sets. Refusals tried in a copy (audit_dec2/fix.sh). AUDIT.md.

## 26 Dec: STACK.md, 188 slots + p8 as default
- --spec: ready but for the default itself, a memory check in ordinary runs and one run with nothing named. --chat: three small repairs (tried in copies, stack/) and run R1. Lent slots not given back: confirmed, Cache::reopen() repairs it on the CPU.

### 26 Dec: audit of b380ba7b (A) and 9fa4a7b0 (B)
- Both PASS, AUDIT.md. Scripts audit_dec3/, audit_sb/. Builds of the audit deleted; sources come from `git archive` of the two commits (see faults.py for the folder it expects).
- Old builds s3 to s6 deleted, checksums in cleanup_s3_s6.txt.
- merge-stack1: not started, no branch yet. Base will be b380ba7b. Material: STACK.md, stack/reopen.diff, stack/chat_state.diff.

### 26 Dec: iq1m/merge-stack1 (base 44921f7f), CPU only, no card run
- Commits: f71ede7d default of --spec with draft model (auto, 64:2498560, p8; VJ_SPEC_STACK=off = as before), 07ce1e6c card memory judged with more than 36 slots and told in chats, 2a796846 Cache::reopen() for a new text, 4c4bc462 own test cases for the probe, a138f755 chat behind a stored state of any length that fits + slots line, 48860f06 test of the memory verdict (HEAD). Release build stack1r (build_r.sh): the two core objects that read ram_cache.hpp came out byte-equal to dec3b, so launches are the same.
- 176,128 bytes per pass on card 0: cause NOT found. READ: no allocation, map or code load of the engine per pass. Each SPEC-MEMORY line now also names what this process alone holds (fdinfo drm-memory-vram); if `used` grows and that does not, it is the driver or another process. If both grow: count alloc and map ioctls around empty_target, KeptState::put and the first step. Size: 100 passes = 17.6 MB, no danger for the 64 MiB.
- Whole loans of the cache (lend()) are not given back by reopen(); --spec and --chat use only rolling slots.
- R1, R2: ms1/r1.sh, ms1/r2.sh, readers r1_read.py, r2_read.py (rules fixed before any run, tests with planted faults). R2 is an exactness and function check of the default, gate kind exact; not a level, because the probe costs host time.
- R3 (tiles keep a state), prepared, not built: the state after tiles is complete (chat quality already does KeptState::take(e,b,false) there). Missing are three lines in iq_chat_run.hpp behind read_whole(): with VJ_CHAT_KEEP=CHAT:FILE `k.take(e,b,true) && k.save(FILE.state, LongPlace::checksum(text,text.size()))` and the words as int32 in FILE.ids; refuse an odd length (LongPlace wants pos%2==0) and an existing file. The reader is LongPlace (iq_spec_long.hpp:57-70). The words behind the kept place must be in FILE.ids too, 192 per place that --spec shall write from. Then iq_far_state moves it, CPU only.

### 26 Dec: merge-stack1 after clctx's audit (AUDIT-STACK1, PASS 48860f06), HEAD 94e42954, build stack1f, CPU only
- 94e42954: with empty slots in front, clctx's model gave wrong K/V rows for reopen() in the middle of a text plus a prefetch before the reservation (the program never does that); prefetches now wait for the reservation.
- F1, F2: verdict at the end of decode(), test_spec_room. F3: reopen() puts empty slots in front (54 of 54 loads without throwing an expert out behind 262,144 words). F4: VJ_SPEC_STACK=off gives no slot back, start line says so.
- r2_read.py, r1_read.py changed BEFORE any run (written in their headers): r2 has a third result OPEN (exit 3); 36 memory readings; end verdict of the program. r1 checks KL, gap and filled slots as numbers.
- 176,128 bytes: clctx counts one unit per opened text, not per step; source still open. "this process alone" in the R2 and R1 logs decides whose it is.
### 26 Dec: after R1/R2: 1ac847c0 (build stack1g), repair e75de995 (branch iq1m/text-weights, worktree stack1w), CPU only
- R1 FAIL only "matrices": --chat never printed SPEC MATRICES. The reader's self-test had written that line by hand. Now both tests run on the real logs ms1_r1 / ms1_r2; lines no real log has shown are checked against the program text. That found two more hand-written errors (the "N new words" form of the late line, "LEAVES" in the replay line); neither changed a verdict.
- p8 in ms1_r1: DENSEP8 active, printed in the branch that only a matrix stored as p8 can reach, after its launch was accepted (flow_m6.hpp:1656): cards 0, 1, 2, rows 1 to 6.
- 176,128 bytes per text: DeviceWeights lives in the target's workspace, upload_dense keeps card memory to the end of the program. Counted on the recording device: exactly one buffer per text on card 0, nothing by reset, sync or putting a state back. Repair: the backend keeps the copy. ms1/weights.sh, test_iq_text_weights.
- Number of drafts differs between equal texts: the draft rule learns its costs from measured times (ram_draft_loop.hpp record()).
- e75de995: launch lists of 36 cases equal to stack1g but for the one upload with its wait and the number of its buffer (ms1/lists_w.py, lists_w.log). stack1g against stack1f 36 of 36 byte-identical (ms1/lists_gw.log).
### 26 Dec: ms1_r1b (stack1g) PASS by its seven rules; OPEN: chat 3 parts from chat 1 at word 159
- MEASURED: message 1 bit-equal (KL 0), 158 equal answer words, then 103764 (chat 1) against 11550 (chat 3); behind it the two texts say the same with the two names swapped. 81 and 83 steps, 67 drafts each. In ms1_r1 both chats wrote 103764 there.
- **OPEN: near tie or not is not known.** The log holds no margin and not the cut of the steps, so the exact step of the two chats cannot be repeated from it.
- RULE, written before any run that measures it (coordinator, 26 Dec): both words are scored behind message 1 plus the 158 equal words, ONE WORD AT A TIME. The lower of the two at most 0.15 below the best word = NEAR TIE. Above that = reported with both widths, no quiet pass (reader: OPEN, exit 3). Steps of several words are always told beside it and never turn the verdict.
### 26 Dec: 399a9184 (branch iq1m/chat-parting on e75de995, worktree stack1p, build stack1pr), CPU only, not audited
- Chat checks print "MEASURED CHAT PARTING" at the first parting place by themselves: one word at a time (gives the verdict), then the steps of both chats once more. Only with VJ_CHAT_CHECK, behind the last chat, outside all times. A later message is read at once with the answers before it, not as the chat did: its steps may then not give the words again, and the line says so.
- VJ_CHAT_PARTING=ms1/place159.txt: the place of ms1_r1b, one word at a time and at all 20 places in steps of 2 to 6 words. The exact steps of ms1_r1b are lost: its log has no step lines.
- r1.sh now runs stack1pr with that file: first card run of e75de995 and the margin in one load. About 11 s per pass booked, 2 passes for the place, 3 more if the chats part again (ESTIMATE); ms1_r1b was through at about 153 of 285 s.
- It can ride in clctx's second chat-save job: 7381bece already holds e75de995. Merge 746a6dad (iq1m/chatsave-parting, worktree stack1s; two conflicts in iq_chat_run.hpp, both sides kept; test_chat_run 671 and test_chat_save 222 checks pass, no release build). Job `two` then only needs VJ_CHAT_PARTING=.../ms1/place159.txt (it has VJ_CHAT_CHECK=state2 already); judge with `r1_read.py place LOG`. Job `one` has VJ_CHAT_CHECK=0 and refuses the variable.
- Without new code nothing in --chat prints a margin. --spec with VJ_SPEC_SAMETEXT would, but needs its own load and reads message 1 six words a step.
- r1_read.py: eighth point "parting", three results, exit 3 = OPEN. ms1_r1b read again: seven rules PASS, parting OPEN. Test: 53 cases on real logs; the parting lines come from the real function on stand-ins, no card log has one yet.
- test_chat_run 671 checks; ms1/mut_parting.sh: 10 planted faults, 9 fail a check, 1 (parting without a check run) ends in a crash.
- 26 Dec: audit of clprefill's step trace e4be0f05: AUDIT-STEPTRACE.md, program PASS, reader FAIL (p8 _h_ kernels taken for the shared expert).
- 26 Dec: audit of clctx's save1m (one, two, three; program 7381bece): PASS for the card run, three notes. AUDIT-SAVE1M.md.
- 26 Dec: AUDIT-STEPTRACE.md third part: read.py 9280c2e7 PASS; late signal of slow.py is real (not clock, not card 1), cause open.
- 2026-12-26 Audit of clctx's chat slots (078823f1, chat-auto-1m): PASS, no P1/P2, three P3; own slot test with 48+92+808 lent slots clean, iq byte-equal, noise of the 36-slot loads 201 to 765 us wait. AUDIT-CHATSLOTS.md
- 2026-12-26 ms1/start_chat.sh: one temporary folder per run (mktemp, removed by trap), replaced by rename; three runs at once pass, folder also gone after TERM and after an error. Old file: start_chat.sh.bak-onefolder.
- 2026-12-26 Card memory behind the margin check: 6c19ce35 on 746a6dad, branch iq1m/chat-margin-memory, worktree stack1m. test_chat_run 692, three planted program faults fail 5 checks each. r1_read.py: point "margin memory", only for logs that announce it (67 cases). No release build, no card run; waits for a second look and the next merge.
- 2026-12-26 Host threads off the display card's processor: 32d6f026 on 746a6dad, branch iq1m/host-cpus, worktree stack1m, build stack1c (ms1/build_c.sh, base clctx/marginf). tools/iq_host_cpus.hpp, test_host_cpus 57 checks, 8 planted faults each fail; dry-run outputs of --spec and --chat equal to marginf (746a6dad); only iq_prefill_decode.o differs. VJ_HOST_CPUS=all = off. No holding on one processor: in look1m 0 of 64 steps with a move have a gap over 100 us. RAM copy, Engram and loop helpers are kept off too. Not run on the cards.
- 2026-12-26 BUDGET-100.md (scripts budget100/, SIMULATED on today's 1M times): 100 tok/s average not safely reachable with known gains: low 85.3, middle 90.2, high 99.1 (needs 30 % repaired draft words). Alone, training would have to repair 57 %. Second draft word and other draft rules stay dropped; looser acceptance +0.6 to +2.6 %, not lossless, user decides.
- 2026-12-26 AUDIT-RECORD.md: recorder 21469dd9 passes (36 of 36 launch lists equal staging, 8 planted faults caught, object byte-equal); FAIL only for the rules: new and old code texts share names, rule 1 leaves its texts open.
- 2026-12-26 r1_read.py and r2_read.py: their own tests read the program text from fixed commits (1ac847c0, 399a9184, 6c19ce35) instead of worktrees; rules unchanged. Old files: .bak-worktree.
- 2026-12-26 loops/: do we loop at the scoreboard places? No log holds the words. Switch VJ_SPEC_WORDS=1 (ec8df57a on 42f812a1, branch iq1m/spec-words, worktree words, build words1). Loads words.sh short and 1m (1mq only if a 1M place loops), reader words.py with the 10 % rule. Hint from kept words (hint.py): p-trial looks like a loop from about word 87 on, no 1M place has a whole third like the known loops. No card run yet.
## 26 Dec evening: loops at the 1M places, audits
- merge4 0ea964d5 PASS (clctx/work/AUDIT-MERGE4.md). fc5ba07d PASS with one P2 (clprefill/work/INBOX.md).
- pnq (question behind the novel at 1M) loops: MEASURED 68 % plain, 50 % drafted. It lists phrases that stand only in the man page repeated 51 times ("mountain station", "violet falcon 984 silver"), so the page feeds this loop. pn1m@1047936 loops on words of the novel itself. Loops also come without the page: 7 of 8 bare novel and paper beginnings of 192 words (draftrec1, without start word), p-trial at 1,200.
- loops/words.sh 1mn = six more candidates, order and rule in loops/pick.py; 12kq = the two looping places again behind the same novel words without the page. Texts: loops/mkcand.py. Limits: writing at 1M at most 512 words behind the mark (program takes texts up to 1,048,064).
- CORRECTION: "5 and 6 rows 4 % at clean places, 28 % at loops" mixes short and 1M. At 1M: 7.5 % over the three clean places, 9.2 % over all four of RANK-1M (score1m_stack, score1n_stack).
- Better 1M state, statement only (nothing built): the state is made of separately read passages anyway, so the front can be several different passages instead of one. Existing tile reader, one passage per load, no fork: 12,288 words about 113 s (MEASURED novel_read1: 182 s wall less 68.5 s fork), 20,480 words about 2.2 min (DERIVED). 8 passages about 18 min and 6 to 7 copies each; 51 passages about 1.9 h and no copy. iq_far_state takes only one front: small CPU change needed.
