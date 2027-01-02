# synth: TRIALS
| time | what | result |
|---|---|---|
| 22:40 | rows_bench, Qwen4 Engram file on the SK hynix drive | 822 us per token at 16 threads: a fifth of the read floor if done serially |
| 23:10 | step1, three cards, synthetic weights: plain, again, fast | plain 30353 us, again 30306, fast 31220; all 66 steps equal to the bit. Forecast 12.4 ms REFUTED. Third run (positions 1000+) lost: card memory not yet free |
| 23:07 | arm ffn on the CPU, whole step, 1e-6 | DIFFERS 3e-5 from layer 0 on: flipped FP16 cache values, not the kernels; per launch from equal input at most 4.5e-7 |
| 23:33 | step2: 6 layers plain, ffn, ffn+dense; 42 layers plain with arguments in card memory; plain from position 1000 | 4554 / 3161 / 2693 us; 28757 us (34 steps, bit-equal); 59618 us, attend 745 us a launch. 42-layer arms skipped: proof not finished |
| 00:00 | step3: 42 layers, 66 steps, arguments in main / card memory | plain 29.96 / 29.57 ms, ffn 18.97 / 18.56, ffn+dense 16.97 / 16.60; with the host card memory is slower (18.59 -> 19.71). From 1000: plain 59.35, ffn+dense 46.11. **Fused arms diverge: relL2 up to 0.76 / 0.91, 57 / 58 of 66 other tokens. Cause OPEN** |
| waiting | step4: --pair on the cards (equal input), control arm nudge (one last bit), code in card memory | rule set before the run: pair within 1e-6 and nudge as far off as the arms = amplification; pair over 1e-6 = kernel fault, name the kernel |
| 00:22 | step4 | pair on the cards: 2439 parts, 0 over 1e-6; nudge drifts as far as the arm (0.93, 59 of 66 tokens): rounding amplified, no kernel fault. ffn+dense 17.41 ms, + code in card memory 12.92, + arguments 12.30 (81.3 tok/s) |

| 00:39 | Step5 forecast: flow early send vs 12302 us; DERIVED 252.8 us, refuted below 200 | CPU differential addresses PASS 132 positions, 3 ranks, 83 sends/rank; MEASURED real flow guarded 1.28e-7 vs double. No speed claim. |
| 00:39 | Units and head | DERIVED 232.38 and 40.84 us. CPU MEASURED 366 packed units 0 differ; all rank launch bounds PASS. |
| 00:39 | Attention | REJECT b90a5429: strict text 49808/78076 B. REJECT 880320bb: CPU 1.02e-6 at 511. 0644d029 real CPU 4.18e-7 at same point. Before any TP3 job use corrected compact modules only. |
| 00:42 | MEASURED step5.log, rc=0, 42 layers, synthetic, 66+66 steps alternating, 85 sites at both ends | 12173/42206 us base; +screen 12011/42088 (83.3/23.8 tok/s, 31.9/9.1% ceiling); +forward_local 12300/42402; +forward 12279/42354; +forward+screen 12155/42221. All logits bitwise exact; greedy screen saves 162/118 vs 40.84 forecast, head alone 306->158/159. DEAD END early send: -252.8 forecast vs +106/+148 actual. Reprice overlap 21/48 us vs local; producer costs 127/196 more than baseline. Do not book uncovered transfer cost as gain. |
| 00:46 | CPU units6.log | MEASURED guarded 42 layer same-input pairs positions 0: 84 sites, 41 FFN halves, 146 products worst 4.9e-7, expert IDs exact. |
| 00:46 | Balance push2 probe | MEASURED medians layer1 replicated 20.8 vs split15 24.8, layer2 34.24 vs 32.8. DERIVED 30*1.44 - 12*4 = -4.8 us, no step claim, do not switch on alone. |
| 00:47 | MEASURED step6.log rc=3, explained, compact forecast 610 us | 12037->10790 (92.7 tok/s 35.5% ceiling), 41987->10992 us (91.0,34.8%) NOT EXACT: 50/60 tokens different; 66/66 over tolerance both. First trace layer 2 FFN input 1.062e-6 short/4.398e-6 long. No timeout. Same with/without screen. No gain credited, compact OFF. |
| 00:55 | MEASURED step7.log rc=3 explained | +units 11988->11735 us short 42112->41883 long, 253/229 vs 232.38 forecast. Raw controls 180 comparisons worst relL2 2.105e-7 PASS; all 132 final scores exceed tolerance, 46/57 tokens differ. No exact speed credit. Raw IQ3_XXS retained. |
| 00:55 | Step8 CPU validation | combined8 first assertion used producing layer instead of consumer HC matrix; fixed oracle indexing, 132x3 PASS. early8 mistake: different scratch addresses compared in test. Matched addresses PASS early8b. First early module did not match ffn hash: missing 3f659226 router-first hook, restored and rebuilt identical SHA. No card run of wrong binary. |
| 01:01 | MEASURED step8 rc3, explained, before system crash | base 12070/42148 us vs +site4 11901/41962, +early 11939/42062, combined 11843/41908 (84.4/23.9 tok/s = 32.4/9.1% ceiling), all bit exact, combined saves 227/240 vs 531 forecast. +slice 10422/11322 and +heads 11634/41677 FAIL (46/59 and 53/57 different tokens) despite same-input comparisons within 1e-6. All four 9871/10695 us 101.3/93.5 tok/s, 38.8/35.8%, WRONG 43/64 tokens different. No gain credited to slice or heads. |
| 01:13 | MEASURED CPU engram9, preflight9 | 16 real-coefficient cases bit-exact vs original, worst 7.49e-8 to double. Host range check rejects 19 malformed calls. Simulated 1069014 dispatches across 132 positions, three ranks and four arms passed. GPU requires actual allocations checked before launch. |
| 01:17 | guard9 exact safety job MEASURED | Before queue activation checked 6760 actual dispatches (including generation); one synthetic step status PASS and all 378 local Q/K/V trace checks bit exact. Not timed. |
| 01:20 | Next bundle CPU | 79 quartet sites 512 threads, best interleaved IQ4/3 grids, 3 layers at 1000 guarded test PASS partial 4.5e-7. 42 layers all ranks 132 positions exact tile coverage; 24 negative guard tests. Proof 126.4+140.8=267.2 us DERIVED. |
| 01:21 | MEASURED step9 c7b3a121 (immutable eng­ram9 binary; log commit is later CPU work), rc=0 | +q480 and +engram both exact 132 steps. Base 11924/42017 us. +q480 11706/41816, +engram 11825/41940, combined 11651/41730 us (85.8/24.0 tok/s, 32.9/9.2% ceiling). DERIVED forecast 260.48, MEASURED 273/287 saved. Mean-rank Q 609->410, apply 119->73: 18.2 us/layer above 15.125 hypothesis. Reprice epilogue credit to 46us total. Rest 109/108 vs 30. |
| 01:29 | CPU-only 40f66b77 and 6eeebefc | MEASURED 396 packed joins exact, guarded 7-layer same-input max 4.7e-7, 42-layer all ranks address PASS. Prefold+IQ2 1079154 simulated dispatches PASS. DERIVED 161.33us total, not a standalone job. |
| 01:31/36 | guard10 one step safety PASS, step10 MEASURED rc0, actual allocation checks 1078086 | +grids 11653->11454 short (87.3 tok/s 33.5%), 41753->41598 long (24.0 9.2%), zero relative logit error and same tokens, 199/155 saved vs 140.8. +quartet -43/-14 vs 126.4 and combined 11465/41611, 11/13 worse than grids. Refuted; keep grids only. |
| 01:36 | CPU preflight Q8 exact v1 | q8exact11.log REFUSED before any card access: reference Q dispatch incorrectly retained short symbol and 256 threads with 120-group native payload. Fixed to native nb8 and 128 threads; repeat in q8exact11b.log. |
| 01:38 | MEASURED guard11 exact only, 0cd187d6 | 6856 allocated dispatches validated, single-step status PASS. 378 Q/K/V comparisons exact and 42 IQ2 raw controls worst 4.557e-8. |
| 01:38:51 | HUNG CARD, step11 rc1 sec=0 | GPUQ CARD GUARD refused before admission. CARDS_DOWN since flow/roles2. No timing, no gain, no retry pending coordinator. Forecast 455 us untested. |
| 01:46 | CPU ONLY wait proof 92338889 | waits11b.log 58740 TP3 sites, 1160676 model dispatches, all 5 step11 arms. Consumer-first positive and timeout controls PASS, ISA deadlines verified. No card run or speed credit. |
| 01:54 | step11b MEASURED 5 arms synthetic TP3 rc3, explained, guard11 frozen binary | q480 11518/41589 us -> +q8exact instead 11154/41261 us = 89.7/24.2 tok/s (34.4/9.3% ceiling). All 132 logits byte-exact and same tokens. 364/328 vs 294 forecast. +prefold exact -76/-13 vs 106.65 REFUTED. IQ2 -82/-33 vs 54.68 but NOT exact: all 132 logit arrays differ, 48/60 token changes despite 504 same-input raw checks <=5.58e-8; combined 11003/41164 also rejected. |
| 01:58 | CPU ONLY ordered long, new largest gap | step11b exact arm attend 1907.60/32021.78 us. Ordered direct/split 252 sampled real projections bitwise vs plain, 9.56e-7 vs double. 13056 bad dispatches refused, ordered12.log. First stack header bf831d7e refused the q8exact combined sparse label as intended; imported e0f8fe47 behavior with grid/bytes checks. screen12c.log 1880613 simulated launch checks, 1629936 model dispatches, 82236 TP3 sites. No speed claim. |
| 01:59 | CPU stack and head6 | stack12.log legacy local cuts 108 lists incl wrap, bitwise Q8 on sampled real tensors worst 1.25e-7. Screen6 modules match balance v2 SHA, 32 guard negatives. finalcpu12.log seven arms including ordered alternatives and stream split PASS. No hardware evidence; awaiting coordinator wait review. |
| 02:50 | CPU, block table from core trace1 (real weights) | Hypothesis "3 ms lost between probe and step" REFUTED: DERIVED 1.06 ms, of it sites 664, unpacked small experts about 340. Skew of cards 78 us. work/blocks/trace1.txt |
| 02:56 | CPU, real13 (20da1b38) | 14471316 launches of 6 arms inside their allocations, cached = fresh; 198 experts byte equal to the packed file; wait proof 11748 sites PASS (real13-cpu.log, real13-waits.log). iron-rule PROVED 316.6 us. No speed claim. |
| 02:58 | CPU, first11/first12 against the CPU reference, 60 short positions | geomean relL2 8.97e-4 / 9.51e-4, first12 closer in 20 of 60. No gross fault in +q8s; near tie of the long case still OPEN. |
| 03:02 | real13guard, one step per arm, rc0 | 5211 launches checked on real addresses, status 0. No speed claim (one step). |
| 03:12 | real13speed, proof synth-real-units, rc0, junction 76 C | MEASURED cards 9835 (q8s) to 9491 us (q8s+units+iq2) = -344, token to token 10426 to 10121 = -305 us. Above the 200 us line. NOT accepted: long case logits differ from q8s by relL2 1.7e-2 to 5.5e-2 from the first generated token, no control yet. |
| 03:12 | same run | "whole" of all earlier runs leaves out the read-back of token and status: +103 us per token (DERIVED). Compare only "token to token" with a tok/s goal. |
| 03:11 | CPU, q8s arm test repaired | The old test ran only pass 0 (765280 launches, no fused arm). Now 4 arms, 2532268 launches, 0 differ; fails if a list has no q8s. work/q8s-arm.log |

## real15best 03:22 (engine 7eea9029, heat guard stopped it in entry 2, rc 75, no fault). ONE round only
MEASURED, medians, us, cards / token to token. U = q8s+units+iq2.
| case | U | U@site | U@lean@site |
|---|---|---|---|
| long, position 1200 | 9583 / 10027 | 9433 / 9904 | 9437 / 9767 |
| a, 150 short steps | 9020 / 10340 | 8895 / 10302 | 8875 / 10196 |
| en | 8838 / 9281 | 8724 / 9204 | 8726 / 9128 |
| de | 8843 / 9311 | 8712 / 9156 | 8721 / 9123 |
| code | 8849 / 9301 | 8710 / 9161 | 8730 / 9142 |
- @site: 114 to 150 us less on the cards. @lean on top: token to token -137 long, -106 a, -76 en, -33 de, -18 code. The proof's line (50 us) is met in 3 of 5 cases, one round. Every best logit bit equal.
- Case a waits 1300 us outside the cards against 440 elsewhere: new tokens, so the table rows are read before the step (uring.log MEASURED: 65 cold rows 960 to 1000 us).
- ACCEPTANCE (coordinator's rule: kernels against double / difference to base over the one-bit nudge / distance to CPU reference over the base's, 60 short positions):
  - q8s: 1.6e-7 / 1.39 / 1.06. Accepted.
  - units+iq2 on q8s: 2.6e-7 / NOT YET MEASURED (job real16trace) / 0.76. Open.

## real16guard 03:32, real16speed 03:41 (engine af995c91da067239, source a3963a07, proof hy41-gate-beside, rc 0, memory at most 65 C)
Arms A = q8s+units+iq2@lean@site, B = A+beside. One load, order A,B,A,B; the repeated entries run only the profiled case, so long and en have ONE round each.
- MEASURED cards / token to token, us: long 9493/9875 -> 8992/9382 (-501/-494). en 8768/9113 -> 8512/8882 (-256/-231). prof 8799/9166 -> 8502/8884 (-296/-282). Forecast 291 short, 600 long: held short, about 100 short of it long.
- Speed now: 112.6 tok/s short, 106.6 tok/s at 1200 (DERIVED from token to token).
- Repeat of A: 0 of 126 best logits differ. Tokens of long equal in all 12. Tokens of en (free running, 40) part after 24 generated: 9297 against 41174, no control for that yet.
- ACCEPTANCE of beside: kernels 3.7e-7 to double (attn beside4), nudge ratio OPEN (real16trace), CPU reference OPEN (dumps come with real17speed).
- The queue log names commit 2284f46b, because the branch moved on while the job waited. The binary is the one above.

## real16trace 03:50 (rc 1: time limit, clean stop; both weight orders took 126 s to load)
- Complete: base (q8attn arm) and its one-bit control, 1208 steps. q8s+units+iq2: 316 steps. real16-trace-diff-U.log
- q8s+units+iq2 against the base, 316 steps: logits difference / control 2.14 (geometric mean), larger in 213 of 316; other best token 6 steps, control 3 in the same range. First other expert step 33 (control step 1). Below 3. The complete text follows in real16trace2.

## real16trace2 03:57 (rc 0): ACCEPTANCE by the nudge control, 1208 steps, base and control from real16trace
| arm | kernels against double | logits difference / one-bit control | other best token (control 62) | distance to CPU reference over the base's |
|---|---|---|---|---|
| q8s | 1.6e-7 | 1.39 | 78 | 1.06 |
| q8s+units+iq2 | 2.6e-7 | 1.44, larger in 787 steps | 72 | 0.76 |
| q8s+units+iq2+beside | 5.0e-7 | 1.06, larger in 705 steps | 77 | 0.20 (real17-reference.log, 60 positions, all best tokens equal) |
- q8s+units+iq2 is ACCEPTED. The 2.14 of the first 316 steps was the start of the text, where the control had moved fewer experts.
- Long text: both arms give the ninth token 5438 like the base arm; the control gives 4585. Which one is right stays open until the CPU reference of the long case exists.
- Logs real16-trace-diff-full-U.log, -X.log. Traces deleted.

## real17guard 04:02 (engine 70ed662aada77467, source c3229729, rc 0): X, X@join, X@join@card, X@join@card@next, X = q8s+units+iq2+beside, all @lean@site
- 6108 launches checked, status 0, one step and then five: 0 best logits differ for every form. @next recorded 3 of 5 steps ahead. No speed claim from six steps.
- q8s+units+iq2+beside is ACCEPTED (04:30): all three numbers inside the rule.

## real17speed2 04:21 (engine 70ed662aada77467, source c3229729, proof synth-join-card, rc 75: heat guard at 72 C in entry 3, clean stop). ONE round, no stamps
X = q8s+units+iq2+beside, all @lean@site. MEASURED us, cards / average token to token without the outer tenths. Every best logit bit equal in all cases.
| case (steps) | X | X@join | X@card |
|---|---|---|---|
| long, 1200 (1199) | 9150 / 9378 | 9420 / 9623 | 8966 / 9204 |
| en (27) | 8638 / 8878 | 8881 / 9121 | 8446 / 8727 |
| de (34) | 8613 / 8871 | 8911 / 9168 | 8443 / 8712 |
| code (29) | 8635 / 8874 | 8898 / 9118 | 8444 / 8730 |
| tool (216) | 8854 / 9065 | 9100 / 9316 | 8667 / 8889 |
| new, 110 of 147 steps generated | 8727 / 9640 | 8973 / 9908 | 8559 / 9472 |
| prof (42) | 8632 / 9057 | 8882 / 9318 | 8451 / 8853 |
- @join REFUTED: 243 to 298 us SLOWER on the cards in 7 of 7 cases. Off. 78 launches fewer did not pay (again a dependent fusion).
- @card HOLDS: 167 to 192 us less on the cards in 7 of 7 cases. Forecast 111 DERIVED + 170 ESTIMATE. Values are the same bytes. Kept.
- X itself differs by load: long 8992 in real16speed, 9150 here. Compare only inside one load.
- New tokens cost about 1000 us more than prompt tokens on the way between two steps (median 9763 against 8873).

## real18guard 04:28 (engine 41aa44d7b97d19d0, rc 0): X@card@lean against X@card@next, one step, then five: 3408 launches checked, status 0, 0 of 18 best logits differ, all steps recorded ahead. No speed claim.

## real19trace 04:42 (engine 101e808fa47beb5f, source e7d338fb, rc 0): X@card@site@ahead, blocks/card-8.txt and card-1090.txt
- MEASURED: 8462 us on the cards near position 14, 9064 near 1100 (unstamped steps between the stamped ones); long text with @ahead 8966 on the cards, 9008 token to token.
- THE CODE LIST COSTS TIME. ffn's ahead_speed ran the same arm with real16/pack.txt: en 8309 to 8318 us. My runs with the union list for @join (real17, real19 pack.txt): en 8446 (real17speed2, X@card), 8462 here. X without @card: 8512 with the real16 list, 8638 with the union list. DERIVED about 130 us, from different loads. The slower blocks are mostly those behind kernels with more preload targets: site_ffn +2.1 us per launch, values +2.8, expert_down +1.4.
- real17speed2 compared X, @join and @card all on the union list. The gains are paired inside that load. @join is still refuted (its loss 243 to 298 us is larger than this effect), but its size is not free of it.
- Repeated as real19trace2 with a list for this arm alone (pack-best.txt).

## real19trace2 04:55 (engine 101e808fa47beb5f, rc 0, load average 42 at the start): the same run with a code list for this arm alone
- MEASURED 8293 us near position 14 and 8880 near 1100, against 8462 and 9064 with the union list (separate loads): the wrong list cost 169 and 184 us. Long text with @ahead 8786 on the cards, 8819 token to token (113 tok/s DERIVED).
- GAPS-REAL.md is written from this run (blocks/best-8, best-1090). card-8 and card-1090 are superseded.
- ffn's ahead_speed (paired, 04:37): new tokens 9571/9802 (@lean) -> 9304 (@next) -> 8642 us (@ahead) = 115.7 tok/s DERIVED. 0 best logits differ.

## real20sites 05:05 (@sitelog, engine c834a2256146614b, rc 0, bits equal in real20guard2): ONE SITE TAKEN APART, 20 steps, 79 sites, 3 cards. sites-real20.txt
| part of a site, MEASURED | mean us | us per step |
|---|---|---|
| launch: stamp before to first group | 1.22 | 96 |
| own values: streams, weights, folding | 7.37 | 582 |
| barrier | 0.32 | 25 |
| a card really late | 0.25 stamped, 0.02 plain | 20 / 2 |
| link: until the cells of both peers are seen | 1.64 | 129 |
| sums of the group | 1.62 | 128 |
| sums of all groups | 0.74 | 58 |
| scalars, 15 stores, confirmed | 2.17 | 172 |
| last store to the stamp behind | 0.95 | 75 |
| whole | 16.31 | 1288 |
- CAUSE of the largest part, MEASURED: the first own weights come 2.72 us after the cells were sent on cards 0 and 2, 4.48 us on card 1 (behind the x8 slot). Same program, same start, local memory. A wave that has stored to a peer gets its next own values only after both peers have confirmed (vmcnt counts loads and stores, in order). The other three rounds of weights take 0.96 us each.
- The link itself, only when really awaited (two clocks): 3.0 to 5.8 us in the median by pair.
- This also explains +quartet (-43 us of 126 forecast: four loading teams, but the one that sends still waited) and part of +forward.

## real21clocks 05:18, real22guard 05:33: @send, cells of a site from groups of their own. BIT EQUAL (0 of 120 best logits in each run)
- CAUSE PROVED: with separate senders the first own weights come 1.28 us after the begin (4.00 before), own values 582 -> 350 us a step, site 1093 -> 916 (first form, clocks against clocks). Whole step with clocks in both 8386 -> 8243 (separate loads).
- Second form (two loading teams, x.x sums before the wait, products and sigmoids by lane), real22guard, SAME load, ONE round, @lean, no clocks: 8306 -> 8154 us on the cards = -152 (34 steps each); 5-step case 8256 -> 8157. MEASURED. Its clocks with a code list do not exist yet.
- Critical path over three cards (DERIVED from the clocks of the first form): before, own values decided 77 of 79 sites (713 us); with @send the link decides 66 of 79 (370 us), finish and groups 235, sums 126, own 68.
- @sub8 (lane q8) on top: -14 us, not the 86 DERIVED from the one-card test, and all best logits differ. OUT for good (coordinator).
- Cold code: clocks of the second form WITHOUT a code list: first weights 2.40 us, own 5.8, finish 3.17, against 1.28, 4.4, 2.27 of the first form WITH it. So code from card memory costs about 1 us a part. What a line costs once it is in L2 is open.
- real22speed rc 1: the step behind a dumped step was recorded before the values were read back. Fixed: core/hy41_ahead_plan.hpp, ahead-plan-cpu.log.

## real23guard (05:54, rc 0, commit c16fe276, load average 12.6): @send + split_r2 with its choice fetched, first time together
0 best logits differ in cases one, few, part for all arms (@lean, @send@ahead, bundle@ahead). Address check 7062 launches PASS. Junction <= 63 C. @ahead with @send ran for the first time.
MEASURED, one round of 34 steps, case part, us on the cards: base @lean 8302 | bundle @lean 7831 (-471) | @send @ahead 8156 | bundle @ahead 7819. Direction only; the paired run is real23speed.

## real23speed (05:59, rc 0, load average 16.5, start 43 C, junction <= 79 C): ACCEPTED as the new base
Three arms, two rounds, each with its exact code list, all @ahead. MEASURED us, token to token (in brackets on the cards):
| case | base | + @send | + split_r2, choice fetched |
|---|---|---|---|
| new, 109 new tokens | 8624 / 8614 (8572 / 8555) | 8496 / 8494 (8451 / 8445) | 8172 / 8161 (8121 / 8117) |
| long, 1196 given tokens, one round | 8850 (8793) | 8713 (8657) | 8362 (8313) |
| en, 27 given tokens, one round | 8329 | 8187 | 7861 |
@send alone 120 to 128 us with new tokens (152 claimed), split_r2 with fetch 324 to 333 (177 claimed). 0 of 4179 best logits differ, 156816 launches checked. 122.4 tok/s.
- 2026-12-25 09:52 real24first: NOT RUN (queue closed by the hang of core/acc1 on card 0). Repeat it first after the restart.
- 2026-12-25 10:05 way B on the CPU: rows of layer 1 356-370 -> 240-258 us (MEASURED, drives only). Card proof open.
- 2026-12-25 10:24 real24b: rc=75, heat limit in the long case after 138 s. @lines exact, 8 to 52 us (forecast 35). Cause of the stop: four entries in one load are too long; from now on one or two arms per load.
- 2026-12-25 10:33 real24trace: rc=0, one arm, 107 s. New GAPS-REAL.md. No speed claim.
- 2026-12-25 12:02 real26a-d, gu64 against the base of 10:34: -300 / -279 us new tokens, -261 / -250 at 1200 (forecast 277). Exactness rule: FAILS on code (16.85 x), cause one near tie (1.45e-6) that the single nudge did not flip. Lesson: one nudge a text is no yardstick, 9 nudges on code spread from 0.004 to 1.65.
