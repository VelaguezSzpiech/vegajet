# ATTACK PLAN (coordinator, 2026-12-25 12:30; owner: "[quote removed]")
Sources: real24trace blocks minus lin and GuS64 (sum 7562 against 7542 MEASURED), judge.py (best time any engine of ours reached for that work), gguf inventory, ffn verify/launches.py, pre3 account. Script: diag.py. Results are DERIVED or ESTIMATE unless marked.

## Findings
1. Plain step: now 7.54 ms with GuS64. Every block at our best time ever: 5.56 ms = 180 tok/s. Floor with zero loss: 4.0 ms = 250. So 250 raw is NOT reachable with today's weights and split; realistic 6.4 to 6.7 ms = 150 to 156.
2. About three quarters of the floor are dense Q8_0 matrices (6.5 GB read per token over three cards, attn_gate + attn_output alone 3.9), not experts (2.4). Dense at Q4 would give at best 4.86 ms = 206. That changes the main model: owner only, nobody builds it.
3. Dense matrices are read ONCE for several rows: floor for 4 rows only 5.3 ms against 4.0. That is why drafts are the way to 2x.
4. Verify step 4 rows today about 14.3 ms (ESTIMATE): the 3 further rows cost 6.8 ms, of it experts 3.1, sites 1.0, attention core 0.3 (1.1 long), choice + list 0.3, dense + small rest.

## Targets
| | now | target | way |
|---|---|---|---|
| MTP, 3 drafts | 156 to 178 (ESTIMATE) | 230 to 265 | verify step 14.3 -> 9.5 ms, draft step 2.26 -> 1.55 ms |
| decode | 127.7 MEASURED | 150 to 156 | list below |
| prefill | 486 (kernels) | about 820; about 960 with 24-bit products | 512 rows, even products, exchange NOT hidden (refuted 13:08) but halved in bytes; 70 % of the peak |
| 200k / 1M tokens | 46 / 25 MEASURED | about 2x | new index scan, host time per step, then base switches |

## MTP budget, 4 rows, us on top of one row (now -> target)
experts gate/up 2049 -> 1170 and down 1073 -> 590 (best shared read of our engines) | sites 980 -> 300 (rows travel in the same cells; own time per row almost free, SIMULATED) | choice + list 295 -> 150 | dense first/out/gate 690 -> 400 | small attention 360 -> 150 | attention core 315 -> 165 | rest 150 -> 75. Sum 5.9 on the old base -> 3.0.
Owners: loop with the REAL draft model and accepted lengths on real text: draft. Sites with k rows and @k arms: draft2. Attention half with k rows: mtp3. Choice, list, down, dense: ffn. gate/up k rows: balance's kernel (needs the GuS64 layout = owner's yes).
Order: loop first (even slow), then blocks by size. k = 2 and 3 are measured beside 4.

## Decode list (us per step, book value, not best case)
engram2 263 decode3 | own third early beside the site about 290 plain | expert down in 64-row tiles about 160 balance, best case 246 | gap between launches 212 or more plain2, after review | split_lin 60 to 130 split | ffn_first in parallel up to 119 | choice (ffn_in) up to 158 | waiting for table rows about 60. Each of these also makes the verify step faster.

## Prefill
1. whole-model accuracy of 24/20/16 bits (pq, running). 2. 128 rows measured on a card, then 256 and 512. 3. dense: even products (largest 380 -> 279 us SIMULATED); mixing site 119.6 -> 61.4 (SIMULATED). 4. experts on the same principle. 5. exchange inside the product launch (pq2). 24-bit digits last: at most 17 % of the products.

# PATH TO 200 RAW (owner, 2026-12-25 12:28: "[quote removed]"). Needs 5000 us, now 7542 with GuS64
All ESTIMATE or DERIVED. A stage counts only when MEASURED in the whole step.
| stage | step us | tok/s | content |
|---|---|---|---|
| 0 | 7542 | 132 | base + GuS64 (GuS64 waits for the owner's yes) |
| 1 | about 6260 | 160 | decode list above: engram2 263, own third beside the site 290, down in 64-row tiles 160, launch gap 212, split_lin 95, ffn_first 119, choice 80, table rows 60 |
| 2 | about 5610 | 178 | every weight kernel at the best time any engine of ours reached: gate/up -244, down -86, choice -78, q_a+kv_a -82, out/gate/ffn_out -165 |
| 3 | 5030 to 5400 | 185 to 199 | L2 PRELOAD (new) and the remaining split of matrices read whole (routed_up -137, q_a+kv_a -166, floor values; partly already in stage 2) |
| 4 | about 4500 to 4900 | 204 to 222 | dense matrices in 6 bits (Q6_K): dense floor -684. CHANGES THE MAIN MODEL. Only its quality is measured now, on the CPU. No engine work, no file change before the owner's yes |

L2 PRELOAD: during the 80 exchange sites (13.5 us each) card memory is idle. A few groups of the site launch read the first 2 to 4 MB of the next launch's dense weights (address known, independent of the data) into the 4 MB L2. Worth 186 / 278 / 371 us for 2 / 3 / 4 MB. No earlier result on this in our notes.
It uses the same idle time as "own third beside the site": the two gains do NOT add up fully. Refuted if the pair site + next launch gains under 2.5 us, or the site itself gets later.
Checked and closed: lossless packing of Q8 (entropy 7.61 to 7.69 of 8 bits, seven matrices sampled); clocks (sclk 1725, mclk 1140, both at the top state).

## Orders
See RACE.md (owner, 12:35): stages 1 to 3, MTP and prefill, two racers each. Stage 4 is not worked on.

## 12-25 13:12 MEASURED: sending inside a product launch does not hide the exchange (pq2, ov1, rc=0)
Product 175 / 230 us alone (96 / 128 rows), 373 to 490 with sending; hidden share -16 to +28 %. Prefill target therefore corrected (ESTIMATE): products 678 / 0.7 + sites 45 + exchange 199 = 1213 us = 820 tok/s; with 24-bit products 556 / 0.7 + 45 + 199 = 1038 us = 960.
Way: FEWER BYTES (pre3 account, us per token on the x8 card: today 397, without cell numbers 298, sum by thirds and thirds back 199), not overlap.
Copy engine (SDMA): refuted by DeepSeek's lane flow for small blocks (122,880 bytes in 53 to 75 us). Blocks of 0.5 to 1 MB are unmeasured.
Warning for S1 (beside the site) and S3 (preload during the site): stores to other cards and big loads in one launch disturbed each other here. Sites send about 13 KB instead of about 0.4 to 1 MB, so it need not repeat, but measure the site's END in the first probe, not only the next launch.

## 12-25 13:15 First answers of the races
- Own third beside the site (290 us): dropped by plain, SIMULATED (15.6 to 16.1 us against a limit of 12; L1 moves 27 MB for 8 MB of weights).
- L2 preload (186 to 371 us): dropped by plain2, SIMULATED only (0.1 to 0.25 us per pair instead of 2.5). NOT closed: the same simulator gave 120 us for a product that took 175 on the cards (ov1), so it may be too kind to memory. One number from a card decides: the same launch cold and directly again with its weights in the L2.
- routed_up/out split: ffn 0 to 80 us (SIMULATED), plain2 is on another form (forecast 156 minus latency).
- Launch gap (212 us): only with a prepared command program (PM4), which needs the owner's yes.
What it says about the structure: launches behind the sites are not waiting for weights but for their fixed part (start, meeting, serial ends). Rank fixed parts and dependent stages first, bytes second.
Path today (DERIVED sum of ESTIMATES): 7542 - engram2 263 - table rows 60 - S2 (454 booked, 665 more at best) = 6765 to 6100 us = 148 to 164 tok/s; with the command program about 153 to 170. 200 has no proven way at the moment.

## 12-25 13:22 MEASURED: the real draft model inside the engine (draft, loop2, six texts, 192 steps each)
Draft step 2.35 to 2.40 ms (submit to idle). Text of the base unchanged (0 best logits differ on five texts). Accepted of 3 drafts: en 1.16, de 0.90, code 1.57, tool 1.40, own 1.13; mean 1.23. My plan assumed 1.58 to 1.95 (CPU reference, other texts). Slots 2 and 3 are suspicious, draft is checking them against the reference.
Speed with drafts, DERIVED from these lengths, verify step still ESTIMATE:
| | 1 draft | 2 drafts | 3 drafts |
|---|---|---|---|
| verify step as estimated today, mean of the texts | 143 | 146 | 133 |
| target steps (8.6 / 9.1 / 9.5 ms, draft 1.55), mean | 174 | 199 | 201 |
| target steps, code | 182 | 222 | 232 |
So 230 on average needs a round of 9.65 ms or the reference's lengths. Two drafts are nearly as good as three: build k = 3 rows first, choose the number by the confidence.

## 12-25 13:27 CORRECTION of 13:22: slots 2 and 3 of loop2 are INVALID
Cause, proven on the CPU by draft: the engine left the start rows 1 to 6 of the draft block at zero instead of the mask token's embedding. With zero rows the reference gives the engine's tokens in 30 of 30 anchors. Fixed, not yet on a card (loop3).
Accepted on text tool, exact reference, 151 anchors: .821 / .623 / .424 = 1.87 of 3 (the engine had 1.4 over all its steps). The table of 13:22 and "two drafts are nearly as good as three" no longer hold. Tool with the reference's shares, DERIVED, step times still ESTIMATE:
| | 1 draft | 2 drafts | 3 drafts |
|---|---|---|---|
| steps as estimated today | 147 | 168 | 172 |
| target steps | 179 | 229 | 260 |
Still valid from loop2: text unchanged on five texts, draft step 2.35 to 2.40 ms, 0.41 ms host list on top (not in the table).

## 12-25 13:46 Long context, MEASURED by core (acc6_multi, 200000 and 1000000 tokens, 30 positions a case)
No best token changed in either arm (0 of 120). Largest logit difference per case, nudge / fused arm / full arm: 200000: 0.0001 / 0.0001 / 0.0003; varied 0.0001 / 0.0001 / 0.0001; 1000000: 0.0001 / 0.0001 / 0.0007; varied 0.0001 / 0.0002 / 0.0001. Measured like the short texts (largest against largest) the full arm (+beside@next@send@card) FAILS at 1000000. It stays off there until the rule is decided or the cause is removed. Not in this run: lin, lines, two, split_r2.

## 12-25 13:58 Decisions and results
- Accuracy rule decided: 3 x the median of eight one-bit nudges per text. synth qualifies gu64 with it first; if all six texts pass, base 132.6 tok/s.
- PM4 (212 us ESTIMATE, 2.8 %): NOT now. A hang could cost a card reset or the PC, and there are safer gains left. plain2 keeps it ready on the CPU.
- engram2 beside (decode3, en2a): 89 us MEASURED against 210 forecast, refuted by its own limit of 110; in-line form not measured yet (heat guard).

## 12-25 14:00 loop3 MEASURED: draft model with the mask rows fixed, text unchanged on tool, code, en
Accepted of 3: tool 1.97, code 2.10, en 1.70 (loop2 with the error: 1.41, 1.58, 1.18). Draft step 2.35 to 2.39 ms, host list 0.38 to 0.41 ms on top. Speeds below are DERIVED, verify steps still ESTIMATE, host list not included, one step per token position, not a real accept loop.
tool 192 [0.84, 0.66, 0.45] tokens/round 2.95 [('today est', [148, 172, 177]), ('target', [182, 235, 267])] round for 230: 12.84 ms
code 192 [0.85, 0.67, 0.55] tokens/round 3.07 [('today est', [149, 174, 184]), ('target', [183, 237, 278])] round for 230: 13.36 ms
en 192 [0.78, 0.54, 0.35] tokens/round 2.68 [('today est', [143, 160, 160]), ('target', [175, 218, 242])] round for 230: 11.64 ms
all 576 [0.83, 0.62, 0.45] tokens/round 2.9 [('today est', [147, 169, 174]), ('target', [180, 230, 263])] round for 230: 12.61 ms

## 12-25 14:20 pq2 rows2 MEASURED: two rows per lane (half the scalar loads of x) REFUTED
128 rows: dense Q8 products 705 -> 865 us per token (forecast 530). 96 rows: 740 -> 894. Bits equal. The shared scalar cache alone does not explain why products take longer than simulated; "likely cause" of 13:17 is withdrawn as the main cause.

12-25 14:18 rows4 (draft2) MEASURED: 2 and 4 rows in one pass are bit-equal to one row after the other in 7 of 7 cases (up to 600 tokens in); 3 rows equal inside the k4 arm, own arm cut by the heat guard (72 C). Unmerged pass: k=4 29.2-29.7 ms, k=3 22.3, k=2 long 16.0, one row 7.9. Next: rows5 (out, ffn_out, attention half merged), then @spec for the first drafted tok/s.
Raw parts handed over, all below 0.30 ms, none for several rows, parked: attn 277 us, split 103 + 100, plain-site-duo 118, engram2 130-153 MEASURED, ffn 92, @ram 60.

12-25 14:42 spec1h (draft2) MEASURED, en, 191 tokens, same text in all arms: base+gu64 130.8 tok/s; k2 122.8, k3 120.8, k4 114.4, k4 with Q8 drafts + int8 head 119.5. C(2) 11.8, C(3) 16.2, C(4) 20.25 ms. Draft step 2.26 -> 1.48 ms (goal 1.55 reached). Each further row about 4.2 ms, about 3 of it in blocks not merged yet. Next load: @rsplit + @exp, two texts, traces for k = 2 to 4, GB/s per expert kernel.
