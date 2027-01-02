# RACE (owner, 2026-12-25 12:35: "[quote removed]". Replaces the three races of 11:05)
Plan and budgets: ATTACK-PLAN.md. Stage 4 (6-bit weights) is NOT worked on.

| Race | Lanes | Content | Goal, MEASURED in the whole step |
|---|---|---|---|
| S1 known improvements around the kernels | decode3, plain | engram layers as one block 263, own third beside the site 290, gap between launches 212, wait for table rows 60 | -825 us booked |
| S2 weight kernels at our best time | split, attn | expert down 246, ffn_first 119, choice 158, q_a+kv_a with split_lin 82 to 130, out / gate / ffn_out 165; k-row forms come later | about -750 us |
| S3 load weights ahead | plain2, ffn | L2 preload during the 80 sites 186 to 371, then routed_up / routed_out read whole today (floor 137) | -210 us or more |
| MTP | draft, draft2 | draft step 2264 -> 1550 us, real draft model in the loop, verify step 14.3 -> 9.5 ms (k-row kernels of ffn and mtp3 are open to both) | 230 tok/s, text equal to plain decoding |
| PREFILL | pq, pq2 | accuracy of 24/20/16 bits, 128 rows, then 256 and 512, exchange with fewer bytes (hiding it in the products is refuted) | about 820 tok/s, about 960 with 24-bit products, whole 42 layers on three cards |

Judges: synth merges and measures every winner in the whole step. core checks the accuracy of every winner, short and long (acc5_multi first). Neon balance and Neon prefill go on; their results are open to both lanes of S2 and PREFILL.
mtp3 and pre3 rest; their branches and notes are open to the racers.

ACCURACY ("100 % accurately")
1. Decode and drafts: bit-equal is the aim. If the order of sums must change: relL2 <= 1e-6 per kernel AND the six texts within the rule in OPUS-LOOP.md AND no changed best token. Anything else stays switched off and is reported. GuS64 stays out until the owner decides.
2. Drafts: accepted text equal to plain decoding, token by token.
3. Prefill products may use 8 or 16 bits; same rule on the whole model.
4. Every win is exact at short AND at long context, else it does not count.

FULL LOOP: loop.py LANE, one page in OPUS-LOOP.md. Racers go through all steps in order. synth and core write loop.py LANE RESULT after every run.

RULES OF THE RACE
1. Both lanes go for the WHOLE stage, own design, own order. Do not read the rival's folder. Start from different ends: the first lane from the largest item, the second from the last one.
2. Points only for MEASURED in the whole step, same base, same load. Forecasts give none.
3. After a win synth merges it; both start again from the new base, the better idea of each side goes in.
4. New exchange between cards, 256 rows or more, card 1 for prefill: run line to the coordinator first. No PM4 run before the owner says yes.
5. S1 "beside the site" and S3 preload use the same idle time: say in the proof how much of it you use.

SCORE (coordinator writes)
- 11:46 split: split_q 8237 -> 8111 us on the OLD base, bit-equal, but it excludes lin (-262 us), so it does NOT count for the base. Successor split_lin: 60 to 130 us, ESTIMATE.
- 11:50 draft: draft step 3228 -> 2264 us (position 1), 3942 -> 2709 (2048), same drafts (MTP; whole loop not measured yet).
- 13:12 pq2: overlap of sending and product REFUTED (MEASURED, all cards, 96 and 128 rows). Counts as a finding, no points.

12-25 14:08: plain2 moves from S3 (launch gap parked, routed_up split dropped, L2 number still running) to the rows of the verify step: router, top 16, their exchange, sites. ffn stays on S3.

12-25 14:16, owner's order: the races are closed. Active: draft2 (merged verifier, cards), draft (draft step, CPU), prefill (Neon, CPU). All others hand over and rest.

12-25 14:55, owner's order: no Opus agents until the 5-hour usage resets at 18:00. The coordinator does the loop, one Neon agent in decode3 (Engram, head, layer 0 for k rows). Where to resume:
- draft2: chain-full1.sh (replay, then card run full1); after it trace.py and experts.py for the tables. split: hy41/split-rows (one-pass down and grid kernels for k rows, 40 registers, bits and time open). plain: hy41/plain-rows, worktree builds/hy41/plain/w-rows (relay for the x8 card, compile was running). draft: hy41/draft. ffn: core/hy41_draft_rows.hpp on hy41/ffn-parts 792f6763; match_judge.py waits for synth/work/cards/copyref.log.
- 15:46 split (coordinator): one-pass down for k rows REFUTED in the simulator, slower at k = 2..4 in all three formats (split/work/NOTES.md). Do not rebuild it. trace3 (k = 4, code): attention 5.9 ms, experts 5.1, router+choice+ffn_out 2.75, sites 2.4, list 0.33.
- 16:28 draft2 (coordinator): @onelist (choice of 16 + expert list in one launch) ready, CPU checks PASS, forecast 198 us a pass at k = 4 (proof hy41-draft2-onelist). Goes to the cards TOGETHER with decode3's attention core, not alone. ffn_in in the traces is the choice, 13.9 us against 6.5 simulated: likely the wait for the other cards' cells (ESTIMATE), no kernel fault known.
- 17:06 draft2 (coordinator): row rule stays at 0.80 on the product: with C = 11/14/17 it is the best rule tested (rows_rule.txt, 149 en / 163 code DERIVED; measured 149 to 151 / 171). 6 and 8 rows with copying: no gain on en, code, tool, de (policy.txt), about 6 % on copied text only (DERIVED); all merged kernels are built for 4 rows. Not built.
- 17:19 draft2 (coordinator): MEASURED relay3, exact: en 149.1 -> 151.7 (exact code list) -> 154.7 tok/s (+ @relay@onelist), code 171.8 -> 174.0 -> 177.4. New drafted base: `...@site4@k4@many@attn@rsplit@exp@share@few@onelist@relay@spec8h@copy` with pack-k4-new.txt (draft2/work/packlist.py). Every new merged kernel needs a NEW code list.
- 17:33 draft2 (coordinator): MEASURED rmc2, exact: en 155.1 -> 158.6, code 177.7 -> 182.3, copyedit 209.7 -> 219.4 tok/s. New drafted base: `...@k4@many@attn@rsplit@exp@share@few@onelist@relay@rmc@spec8h@copy` (@rmc acts at k = 4 only, 2d83d32d) with pack-k4-rmc4.txt. The run hit its 180 s limit in the last plain control.
- 17:48 draft2 (coordinator), PAUSED at the usage limit. NEXT: (1) copy draft2/down/live23/vj_hy41_down_rows_iq4xs.hsaco into a new copy of eng9 (w2 4d6ce00c, same arguments and grid, update SHA256SUMS), new code list, replay, then one run: base rmc2 arm against it, en + code, at most four arms (180 s limit). SIMULATED k = 4 47.1 -> 37.5 us, k = 3 33.1 -> 29.3, 23 layers = 0.22 ms a pass (ESTIMATE), 0 bits differ. Proof and loop steps still to write; draft2 stands at CARD because rmc2 ended rc=1 (time limit).
  Dead ends (simulator): expert down in groups of 512 with 40 registers (no gain even if the registers were free); reading pairs in IQ3 formats. Gate/up has no single limit. Tools: draft2/work/dssens.sh (which hardware part limits), dssim.sh, dsmk.sh.
- 18:47 draft2 (coordinator): MEASURED pair1, exact: en 154.7 -> 156.6 (@pair) -> 161.8 (+ @rmc v14.2), code 177.6 -> 179.7 -> 185.3 tok/s. C(1..4) = 7.8 / 10.3 / 12.7 / 15.05 ms. New drafted base `...@k4@many@attn@rsplit@exp@share@few@onelist@relay@pair@rmc@spec8h@copy`, code list eng9/pack-k4-rmc14.txt, w2 53148358. At k = 4 v14.2 is not better than v6.2: the simulator does not see what limits the core there.
- 18:50 restart after the limit reset, one owner each: split = expert gate/up (2.73 ms at k = 4) ; draft = more accepted tokens (second candidates, better draft) ; prefill = 1500 tok/s ; decode3 (Neon) = qk and out ; coordinator = ffn_first, sites, combined runs.
- 18:52 draft2: MEASURED trace4, exact: copyedit 223.3 tok/s (rmc2: 219.4), code 183.7. Parts at k = 4: gate/up 2717, down 2125, ffn_first 1375, attend 1565, out 1121, qk 1084, site_ffn 944, ffn_out 872 (coordinator takes it), site_attn 859.
- 19:15 draft: DERIVED, dead ends: second and third choices as extra rows (tree), 5 drafts, limits from the text's own history: all under 2 % mean. Perfect stopping with C = 7.8/10.3/12.7/15.05: en 190, code 205 tok/s. 250 needs cheaper passes: first row 5.5 (en) or about 6.8 (code) ms with 1 ms a further row. All kernel work goes to the FIRST row as well as to further rows.
- 19:19 draft2 (coordinator): MEASURED walk1, exact: en 160.9 -> 164.4, code 186.3 -> 187.5 tok/s with @walk; C(1..4) = 7.8 / 10.25 / 12.5 / 14.52 ms. New base `...@relay@pair@rmc@walk@spec8h@copy`, code list pack-k4-walk.txt, w2 eb4a8bf5. Sites early sending: dropped (loss or under 70 us, DERIVED).
