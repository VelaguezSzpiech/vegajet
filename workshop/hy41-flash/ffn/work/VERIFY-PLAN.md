# Verify step: k = 2 to 4 rows in one pass (CPU phase, 2026-12-25, state 05:40; dense k-row kernels built and simulated, no card run)
Scripts: `python3 -B verify/forecast.py` (step), `verify/chain.py` (tokens per second), `verify/unions.py`, `verify/accept_small.py`. Inputs: verify/blocks8.txt, blocks1090.txt (real19trace), verify/unions.json.
Every step time for k > 1 is an ESTIMATE. The one-row blocks, the unions and (section 3) the accepted lengths are MEASURED.

## 0. STATE 10:15: this section replaces the numbers of sections 1 to 3 (kept below as history)
Base 8166 us (new tokens, short) and 8362 us (new tokens at 1200), MEASURED 06:00. Everything for k > 1 is an ESTIMATE. Tables: `python3 -B verify/launches.py` (all launches, the only source
of step times), `verify/chain.py` (tokens per second, output verify/chain.txt). One-row times per launch: lane split's trace of split_r2, positions 10 to 50 and 400 to 440.
"source": card = the k-row kernel MEASURED alone on a card (rows1.log); sim = simulator; rule = dense rule; count = bytes over the PCIe rate; guess = no kernel and no rule.
rule rows carry 0.44 of the dense rule as expected value: the three products measured on the card needed 0.17 (attention input), 0.16 (out) and 0.44 (ffn_out) of it.

### short: base 8166 us MEASURED token to token; experts read x 1.62 / 2.16 / 2.65 at k = 2 / 3 / 4

| launch of the verify step | n | one row | floor k=4 | +k=2 | +k=3 | +k=4 (low to high) | source | owner | state |
|---|---|---|---|---|---|---|---|---|---|
| inputs, begin, embedding, act | 3 | 11 | 0 | 3 | 6 | 9 (3 to 18) | guess | synth | k data word + tokens of 4 rows |
| engram rows, gather, engram_kv | 12 | 220 | 116 | 24 | 48 | 72 (28 to 181) | rule | q8 / ffn | rows kernel missing; reading up to 128 rows early: draft |
| query_norm | 42 | 157 | 0 | 15 | 30 | 45 (18 to 120) | guess | split | rows as further lanes; missing |
| gate + q_a + kv_a (+ index_k), 1 launch | 42 | 1123 | 1028 | 49 | 94 | 198 (179 to 238) | card | ffn | rows_q8s8a DONE; needs in8 order in the plain step |
| attention core (+ index store, scan, merge) | 42 | 285 | 20 | 105 | 210 | 315 (165 to 540) | guess | attn / q8 | MISSING: union of positions; store before scan |
| q_b | 42 | 343 | 256 | 49 | 97 | 146 (56 to 365) | rule | attn, then ffn | rows form missing (last) |
| k_b | 42 | 217 | 96 | 26 | 52 | 79 (30 to 197) | rule | attn, then ffn | rows form missing (last) |
| values | 42 | 357 | 128 | 31 | 61 | 92 (36 to 230) | rule | attn, then ffn | rows form missing (last) |
| out | 42 | 878 | 768 | 35 | 65 | 128 (116 to 154) | card | ffn | rows_q8s16 / s8 DONE |
| mixing site before the FFN | 42 | 611 | 19 | 163 | 327 | 490 (189 to 918) | count | split / synth | MISSING: SiteKA.M > 1, inbox has 8 rows |
| ffn_first: router + u, tiled | 41 | 508 | 289 | 128 | 161 | 193 (154 to 386) | sim | ffn, split | rows_tile12 bits equal; plain kernel must read tiles |
| choice of 16 per row | 41 | 528 | 0 | 50 | 101 | 151 (74 to 308) | count | split | MISSING: one group per row; 2 x 4.2 KB per row |
| list of distinct experts (new launch) | 41 | 0 | 0 | 144 | 144 | 144 (82 to 246) | guess | ffn | host form dr_list exists; as tail of the choice if it can |
| experts gate/up | 41 | 1107 | 1297 | 749 | 1425 | 2049 (1825 to 2348) | rule | balance, then ffn | MISSING; writes split activations + boost for down |
| experts down | 41 | 679 | 758 | 381 | 611 | 1073 (912 to 1287) | sim | ffn | down_rows bits equal IQ4_XS, IQ3_S; IQ3_XXS (7 layers) missing |
| ffn_out | 41 | 449 | 318 | 102 | 129 | 171 (154 to 205) | card | ffn | rows_lane8 DONE |
| layer 0 FFN: gate, up, down | 3 | 61 | 52 | 8 | 17 | 25 (10 to 62) | rule | ffn | rows form missing (last) |
| mixing site after the FFN, close | 42 | 647 | 19 | 163 | 327 | 490 (189 to 918) | count | split / synth | as above; close writes k rows before the first is read |
| site_head, head, argmax | 3 | 195 | 144 | 24 | 47 | 71 (27 to 176) | rule | draft / ffn | k screens, exact rows by union; confidence compare on the host |
| two launches more than live in place of joined ones, host, stamps, skew |  | -211 |  |  |  |  | difference to the base |  |  |
| **sum** | 645 | 8166 |  | 2251 | 3953 | 5942 (4246 to 8898) |  |  |  |

further us at k = 4 by source: rule 2534, sim 1266, count 1132, guess 512, card 497
step, us low / expected / high: k=2 9804 / 10417 / 11528; k=3 10992 / 12119 / 14112; k=4 12412 / 14108 / 17064

### long: base 8362 us MEASURED token to token; experts read x 1.71 / 2.33 / 2.89 at k = 2 / 3 / 4

| launch of the verify step | n | one row | floor k=4 | +k=2 | +k=3 | +k=4 (low to high) | source | owner | state |
|---|---|---|---|---|---|---|---|---|---|
| inputs, begin, embedding, act | 3 | 11 | 0 | 3 | 6 | 9 (3 to 18) | guess | synth | k data word + tokens of 4 rows |
| engram rows, gather, engram_kv | 12 | 220 | 116 | 24 | 48 | 72 (28 to 181) | rule | q8 / ffn | rows kernel missing; reading up to 128 rows early: draft |
| query_norm | 42 | 158 | 0 | 15 | 30 | 45 (18 to 120) | guess | split | rows as further lanes; missing |
| gate + q_a + kv_a (+ index_k), 1 launch | 42 | 1123 | 1028 | 49 | 94 | 198 (179 to 238) | card | ffn | rows_q8s8a DONE; needs in8 order in the plain step |
| attention core (+ index store, scan, merge) | 42 | 721 | 20 | 359 | 718 | 1077 (300 to 1854) | guess | attn / q8 | MISSING: union of positions; store before scan |
| q_b | 42 | 340 | 256 | 49 | 97 | 146 (56 to 365) | rule | attn, then ffn | rows form missing (last) |
| k_b | 42 | 218 | 96 | 26 | 52 | 79 (30 to 197) | rule | attn, then ffn | rows form missing (last) |
| values | 42 | 391 | 128 | 31 | 61 | 92 (36 to 230) | rule | attn, then ffn | rows form missing (last) |
| out | 42 | 883 | 768 | 35 | 65 | 128 (116 to 154) | card | ffn | rows_q8s16 / s8 DONE |
| mixing site before the FFN | 42 | 626 | 19 | 163 | 327 | 490 (189 to 918) | count | split / synth | MISSING: SiteKA.M > 1, inbox has 8 rows |
| ffn_first: router + u, tiled | 41 | 530 | 289 | 128 | 161 | 193 (154 to 386) | sim | ffn, split | rows_tile12 bits equal; plain kernel must read tiles |
| choice of 16 per row | 41 | 528 | 0 | 50 | 101 | 151 (74 to 308) | count | split | MISSING: one group per row; 2 x 4.2 KB per row |
| list of distinct experts (new launch) | 41 | 0 | 0 | 144 | 144 | 144 (82 to 246) | guess | ffn | host form dr_list exists; as tail of the choice if it can |
| experts gate/up | 41 | 1108 | 1417 | 836 | 1588 | 2282 (2098 to 2527) | rule | balance, then ffn | MISSING; writes split activations + boost for down |
| experts down | 41 | 684 | 829 | 441 | 707 | 1242 (1056 to 1491) | sim | ffn | down_rows bits equal IQ4_XS, IQ3_S; IQ3_XXS (7 layers) missing |
| ffn_out | 41 | 450 | 318 | 102 | 129 | 171 (154 to 205) | card | ffn | rows_lane8 DONE |
| layer 0 FFN: gate, up, down | 3 | 61 | 52 | 8 | 17 | 25 (10 to 62) | rule | ffn | rows form missing (last) |
| mixing site after the FFN, close | 42 | 652 | 19 | 163 | 327 | 490 (189 to 918) | count | split / synth | as above; close writes k rows before the first is read |
| site_head, head, argmax | 3 | 195 | 144 | 24 | 47 | 71 (27 to 176) | rule | draft / ffn | k screens, exact rows by union; confidence compare on the host |
| two launches more than live in place of joined ones, host, stamps, skew |  | -538 |  |  |  |  | difference to the base |  |  |
| **sum** | 645 | 8362 |  | 2652 | 4720 | 7106 (4798 to 10594) |  |  |  |

further us at k = 4 by source: rule 2766, sim 1435, guess 1274, count 1132, card 497
step, us low / expected / high: k=2 10199 / 11014 / 12301; k=3 11551 / 13082 / 15425; k=4 13160 / 15468 / 18956

Not contained: Engram table reads after the draft (up to 200 us a round), draft step itself. The long one-row times are from positions 400 to 440, its attention term from 64-row prefill.
Order of building by expected us at k = 4: gate/up 2050 (balance, then ffn), sites 980 (split / synth, two launches a layer), down (ffn, built), attention 315 short / 1077 long (attn).

## 1. Forecast of the step, us token to token (low / expected / high)
| k | position ~14 to 100 | position ~1100 to 1200 | experts read, factor against one row (short / long) |
|---|---|---|---|
| 1 | 8642 MEASURED | 9159 MEASURED | 1.00 / 1.00 |
| 2 | 10352 / 11021 / 11982 | 11088 / 11941 / 13054 | 1.62 / 1.71 |
| 3 | 11923 / 13166 / 14775 | 12854 / 14469 / 16386 | 2.16 / 2.33 |
| 4 | 13394 / 15306 / 17590 | 14508 / 16982 / 19732 | 2.65 / 2.89 |
Basis: MEASURED 8642 us (new token, short) and 9159 us (new at 1200) for k = 1.
Changed at 05:40: dense products from the simulator (section 8), before 11697 / 14633 / 17484 us short. More than 4 rows are not planned (coordinator).
Where the further rows cost, expected value, us per further row unless noted:
| part | short | long | source |
|---|---|---|---|
| dense products, k = 4 | 542 (was 1268) | 542 | 194 for out, gate, q_a+kv_a, ffn_in, ffn_out from the simulator (was 920); 348 for the other products still by the rule 3.94e-7 us per weight + 0.69 us per launch |
| experts gate/up + down, k = 4, whole step | +3344 | +3741 | 1806 (short), 1816 (long) us MEASURED for one row x union; a further row on a read expert costs 0.15 of an expert |
| attention cores and index | 105 | 359 | long: prefill's 64-row score + values per row, MEASURED at 64 rows (7.2 us window, 11.9 us sparse); short scaled |
| sites (iHC mixing, norms) | 210 | 210 | 2.5 us per row and site, prefill MEASURED at 64 rows; 84 sites |
| exchange | 202 | 202 | 32 KiB per row and sum leave card 1 over PCIe x8 at 6.85 GB/s = 4.8 us; half of it hidden behind `out`. 0 to 403 |
| rest (norms, Engram, argmax) | 48 | 48 | ESTIMATE |

Dense rule: engine.kernel_model, FP32, 3.94e-7 us per weight and further row (2.5 T products/s, 38 % of the card's peak), usual error 10 %.
Two plausibility checks. The first is independent; the second is not fully, because DeepSeek runs also went into the dense rule and the expert share:
- draft's seven-row BF16 products: 447.6 MB in 1137 us MEASURED; the rule plus 800 GB/s for the first row gives 560 + 6 x 88 = 1088 us (-4 %).
- DeepSeek engine, six rows against one, MEASURED: 2.70x (position 16) and 2.53x (position 1200). Here, k = 6: 2.66x and 2.77x expected.
Expert rule: DeepSeek's six-row experts read 3.67 times the experts of one row and took 3.95x (down) and 3.61x (gate/up) MEASURED. That is a share of 0 to 0.12 for a
further row on a read expert; I use 0.15, low 0, high 0.35. kernel_model's own expert rule (time x rows, nothing shared) was fitted to one-row runs only and is not used here.
The simulator is used for the products of section 8; no k-row expert or attention kernel exists yet.
Unions are counted on the true text; after a wrong draft the rows route another token, so the union of a real step may be slightly larger.

## 2. Break-even
Tokens per round (accepted drafts + 1) needed to equal the plain step, expected (low to high). Draft with three tokens: 3255 us short, 3976 us at 2048, MEASURED by lane draft.
| k | draft 3255 us, short | draft 1550, short | draft 3976 us, long | draft 1550, long |
|---|---|---|---|---|
| 2 | 1.65 (1.57 to 1.76) | 1.45 (1.38 to 1.57) | 1.74 (1.64 to 1.86) | 1.47 (1.38 to 1.59) |
| 3 | 1.90 (1.76 to 2.09) | 1.70 (1.56 to 1.89) | 2.01 (1.84 to 2.22) | 1.75 (1.57 to 1.96) |
| 4 | 2.15 (1.93 to 2.41) | 1.95 (1.73 to 2.21) | 2.29 (2.02 to 2.59) | 2.02 (1.75 to 2.32) |

## 3. Tokens per second
Accepted lengths MEASURED on the CPU with the exact FP32 reference of draft and target (verify/accept.log; checked against draft lane's draft_step). Two texts, 294 anchors
each, about 330 tokens, positions below 340: a small sample. Rounds follow each other as in real use (next round behind the last accepted token), all start offsets averaged.
"confidence t": as many drafts as keep the product of the draft's confidences at or above t. Each cell: low / expected / high step cost, in brackets the expected gain over the
plain step. The table reads after the draft (section 5, up to 200 us per round) are not contained: they would take about 1 %.
There is NO measured accepted length at 1200; the two "long" tables carry the short texts' lengths over.

draft_en, short: 294 anchors, mean accepted of 3 1.58; plain 116 tok/s; step us k=1..4 [8642, 11021, 13166, 15306]
| rule | tokens per round | draft 3255 us | draft 1550 us |
|---|---|---|---|
| k=2 | 1.70 | 125/119/112 (+3 %) | 143/135/126 (+17 %) |
| k=3 | 2.17 | 143/132/120 (+14 %) | 161/147/133 (+27 %) |
| k=4 | 2.41 | 145/130/116 (+12 %) | 162/143/126 (+24 %) |
| confidence 0.3 | 2.40 | 146/131/117 (+13 %) | 163/145/128 (+25 %) |
| confidence 0.4 | 2.40 | 147/133/119 (+15 %) | 164/147/130 (+27 %) |
| confidence 0.5 | 2.40 | 149/135/121 (+17 %) | 167/149/133 (+29 %) |
| confidence 0.6 | 2.36 | 149/135/122 (+17 %) | 167/150/134 (+30 %) |
| confidence 0.7 | 2.31 | 149/137/124 (+18 %) | 168/152/136 (+31 %) |
| confidence 0.8 | 2.22 | 150/139/128 (+20 %) | 170/156/141 (+35 %) |
| confidence 0.9 | 1.93 | 139/132/123 (+14 %) | 159/149/138 (+29 %) |

draft_code, short: 294 anchors, mean accepted of 3 1.95; plain 116 tok/s; step us k=1..4 [8642, 11072, 13254, 15446]
| rule | tokens per round | draft 3255 us | draft 1550 us |
|---|---|---|---|
| k=2 | 1.82 | 133/127/119 (+10 %) | 152/144/134 (+24 %) |
| k=3 | 2.34 | 153/142/129 (+23 %) | 172/158/143 (+37 %) |
| k=4 | 2.76 | 164/148/132 (+28 %) | 183/163/144 (+40 %) |
| confidence 0.3 | 2.76 | 168/152/136 (+31 %) | 187/167/148 (+45 %) |
| confidence 0.4 | 2.70 | 167/151/136 (+31 %) | 186/167/149 (+44 %) |
| confidence 0.5 | 2.68 | 167/153/138 (+32 %) | 187/169/151 (+46 %) |
| confidence 0.6 | 2.65 | 170/156/142 (+35 %) | 191/174/156 (+50 %) |
| confidence 0.7 | 2.41 | 160/149/136 (+29 %) | 181/166/151 (+44 %) |
| confidence 0.8 | 2.27 | 158/148/137 (+28 %) | 179/167/153 (+44 %) |
| confidence 0.9 | 1.84 | 137/131/125 (+13 %) | 157/150/141 (+29 %) |

threshold chosen on one text (expected cost), judged on the other, short
| chosen on | judged on | draft us | threshold | tok/s low/expected/high cost | best possible there |
|---|---|---|---|---|---|
| en | code | 3255 | 0.85 | 147/140/131 (+21 %) | 156 at 0.6 |
| en | code | 1550 | 0.85 | 168/158/147 (+37 %) | 174 at 0.6 |
| code | en | 3255 | 0.6 | 149/135/122 (+17 %) | 140 at 0.85 |
| code | en | 1550 | 0.6 | 167/150/134 (+30 %) | 157 at 0.85 |

draft_en, long: 294 anchors, mean accepted of 3 1.58; plain 109 tok/s; step us k=1..4 [9159, 11941, 14469, 16982] ASSUMPTION: accepted lengths of the short texts, step times and unions of position 1200
| rule | tokens per round | draft 3976 us | draft 1550 us |
|---|---|---|---|
| k=2 | 1.70 | 113/107/100 (-2 %) | 135/126/117 (+16 %) |
| k=3 | 2.17 | 129/117/106 (+8 %) | 150/135/121 (+24 %) |
| k=4 | 2.41 | 131/115/102 (+6 %) | 150/130/113 (+19 %) |
| confidence 0.3 | 2.40 | 131/116/103 (+7 %) | 151/132/115 (+21 %) |
| confidence 0.4 | 2.40 | 132/118/105 (+8 %) | 153/134/117 (+22 %) |
| confidence 0.5 | 2.40 | 134/120/107 (+10 %) | 155/136/120 (+25 %) |
| confidence 0.6 | 2.36 | 134/120/108 (+10 %) | 156/137/121 (+26 %) |
| confidence 0.7 | 2.31 | 134/121/109 (+11 %) | 157/139/123 (+27 %) |
| confidence 0.8 | 2.22 | 135/124/113 (+14 %) | 159/144/129 (+31 %) |
| confidence 0.9 | 1.93 | 126/118/110 (+8 %) | 149/139/128 (+27 %) |

draft_code, long: 294 anchors, mean accepted of 3 1.95; plain 109 tok/s; step us k=1..4 [9159, 11941, 14469, 16982] ASSUMPTION: accepted lengths of the short texts, step times and unions of position 1200
| rule | tokens per round | draft 3976 us | draft 1550 us |
|---|---|---|---|
| k=2 | 1.82 | 121/114/107 (+4 %) | 144/135/124 (+23 %) |
| k=3 | 2.34 | 139/127/115 (+16 %) | 163/146/131 (+34 %) |
| k=4 | 2.76 | 149/132/117 (+21 %) | 172/149/130 (+37 %) |
| confidence 0.3 | 2.76 | 152/135/120 (+24 %) | 176/154/134 (+41 %) |
| confidence 0.4 | 2.70 | 151/135/120 (+24 %) | 175/154/135 (+41 %) |
| confidence 0.5 | 2.68 | 152/136/122 (+25 %) | 177/156/137 (+43 %) |
| confidence 0.6 | 2.65 | 155/140/126 (+28 %) | 180/160/142 (+47 %) |
| confidence 0.7 | 2.41 | 146/133/121 (+22 %) | 171/154/138 (+41 %) |
| confidence 0.8 | 2.27 | 143/133/123 (+22 %) | 169/155/141 (+42 %) |
| confidence 0.9 | 1.84 | 124/118/112 (+8 %) | 149/140/131 (+28 %) |

threshold chosen on one text (expected cost), judged on the other, long
| chosen on | judged on | draft us | threshold | tok/s low/expected/high cost | best possible there |
|---|---|---|---|---|---|
| en | code | 3976 | 0.85 | 134/126/117 (+15 %) | 140 at 0.6 |
| en | code | 1550 | 0.85 | 159/148/136 (+35 %) | 160 at 0.6 |
| code | en | 3976 | 0.6 | 134/120/108 (+10 %) | 125 at 0.85 |
| code | en | 1550 | 0.6 | 156/137/121 (+26 %) | 145 at 0.85 |

Result, expected cost, ESTIMATE from MEASURED accepted lengths, NEW tokens:
- Threshold chosen on one text and judged on the other, draft 3255 us, short: English chooses 0.85, code gets 140 tok/s (+21 %); code chooses 0.6, English gets 135 tok/s (+17 %).
  At the high step cost still +13 % and +5 %. Long (3976 us, lengths carried over): +15 % and +10 %.
- The two texts want different thresholds (0.85 and 0.6), but the curve is flat: 0.8 for both gives +20 % and +28 %, 0.6 gives +17 % and +35 %. Proposal: 0.7 to 0.8, to be fixed on a third text.
- Draft at 1550 us: +30 % and +37 % by the same cross test.
- What is left of the further rows at k = 4, short: experts 3344, dense 1626, sites 630, exchange 605, attention 315 us. The experts are now half of it.

## 4. Kernels
| block | reuse with k rows? | decision |
|---|---|---|
| ffn_in, ffn_out, out, attn_gate, q_a+kv_a(+index_k) | no | BUILT, section 8 |
| values, q_b, k_b, engram_kv, layer 0 FFN, head | no: one row is fixed in the registers | the same two kernel forms with other sizes; 348 us per further row by the rule, about a quarter of that if they behave like section 8 (ESTIMATE) |
| expert gate/up and down | no: exp_row1 has one activation set per group. prefill's small tiles need 180 to 1200 us per 256 to 512 tasks | NEW: work list "expert, rows using it"; one group set per distinct expert. Largest single part |
| attention window / sparse, beside | no: query, mask and pool list are of one row | NEW: rows as a further loop over the same cache reads (window: the ranges of k rows overlap in at least 505 of 512 positions; sparse: selections differ, a union list like the experts) |
| index scan, merge, store | scan kernel launched with k queries | NEW form of scan; store and close in order of rows |
| sites, gathers | layout and inbox already have [row], kRows = 8 | HcSiteKA.M > 1 to be written and proved |
| router | per row | NEW: k rows, then the distinct list on the card |
| head screen | int8 screen per row | k rows; exact rows by union |
Experts, later block, pattern to follow: DeepSeek lane clunlock, six-row IQ1_S down, 134 -> 87.6 us (reported by the coordinator as MEASURED; proof ds41-iq1m/clunlock/src,
9b735d23, proofs/iq1-down-rows). One lane computes one complete output row, the 64 lanes of a wave work on the same columns, so activations come once per 64 rows through
scalar registers; the sum over column groups runs inside the lane as the same tree; 16 waves per compute unit, one group. Bit-identical there.
Used for ffn_in and ffn_out in section 8, where it brought the largest part of the gain. out, attn_gate and q_a+kv_a had this split already.

Reused unchanged: weights and their order in memory, cache layout, inboxes (kRows = 8), tags, status word, @card inputs, @ahead queue.
Order of building by expected us at k = 4 (short): experts 3344, remaining dense products 1044, sites 630, exchange 605, attention 315 (long 1077).

## 5. State after a rejected token
Accepted rows a..a+n, rejected a+n+1..a+k-1. The next step writes from a+n+1 on.
| state | what happens | action |
|---|---|---|
| window ring, 1024 slots | a row of 512 + 7 positions never reaches a slot that a later step still needs (DERIVED: overwritten position p-1024 is older than p-511-7) | none, position decides what is read |
| sparse cache | row by position | none |
| raw index ring, 64 rows | slot by position, 7 rows undone at most | none; next step writes the slot again |
| pool key and int8 screen of the key | a pool closed by a rejected row holds a wrong key. Candidates are pools b < pos // 4 only, and before pos passes it the pool is closed again from the raw ring | none, but the store must run before the scan of rows behind the boundary; test below |
| Engram | no state: ids follow from the last three tokens | shorten the token history |
| tags, epochs | advance per step, equal on all cards | never go back |
| host: token list, draft input | h and index selections of row n go to the draft | copy row n, not the last row |

Engram rows of drafted tokens. The draft hands over all 7 tokens at its end, so the rows cannot be read during the draft; only the row of the bonus token can (known when
the verify step ends). CORRECTION to "the rows come early through the draft": the wait before layer 1 does not vanish. MEASURED time for one token's 16 rows 375 us, layer 1 begins
earlier. Rows of all k tokens are requested at once (up to 128 reads), and layer 0 plus dense FFN with k rows lasts longer. ESTIMATE up to 200 us per round, once per round
instead of once per token; not contained in the table. If slots 1 to 3 of the draft are read back before its last slot, the first tokens' rows can start earlier (question to lane draft).

@ahead. The verify step is recorded while the draft runs: a is known then, k is not (it follows from the draft's confidence).
Decision: k is data, not part of the recording. The host writes k into StepInputs before the release, the same word for all three cards; launches have the groups for 8 rows, a group
whose row is >= k returns at once and sends nothing, and a receiver waits only for rows < k. Every wait keeps its time limit and status. The list is released only after k is written.
The draft step is recorded while the verify step runs; its position a+n+1 is unknown, so its kernels take position and accepted row from an input word as well.
Slots: 563 launches per step MEASURED, limit 900 per window; verify and draft are separate windows, two fit into the ring.
A plain step (k = 1) keeps today's kernels and list; a change between the two takes the unrecorded path, as today.

## 6. Exactness: where k rows can round differently from one row
| place | why | rule and test |
|---|---|---|
| dense products | order of additions within a row | same order and split as the one-row kernel; k rows against one row bit by bit |
| experts down, sum over 16 experts | a work list by distinct expert would add in list order | store per row and expert, add in the router's order; bit test with shuffled lists |
| gate/up | clamp and SwiGLU per row | bit test |
| attention sums | groups of positions summed per lane | same tiles by position, mask as "score -inf" and not as a shorter loop; bit test at 1, 511, 512, 513, 1023, 1024, 2047 to 2052 |
| row sees rows of the same step | they come from the FP16 cache | all rows are written before the first is read; row m masks positions > a+m |
| index | row m may use pools b < (a+m)//4, one of them closed in this step | close first, scan after; k = 8 at all four remainders of a mod 4 |
| ties in router, index, argmax | order of candidates | lower id as today; test with equal values |
| exchange | order of the three partial sums | card order 0 + 1 + 2 as today, per row |
| head screen | bounds per row, exact BF16 rows decide | bit test of the best logit |
Tests, all on the CPU first: (1) each kernel, k = 1..8, row m equal to the one-row kernel bit by bit, and 1e-6 against double; (2) whole step in the emulator, k rows against k plain
steps, with streams, cache and logits compared; (3) forced rejection at every n = 0..7 followed by 8 plain steps, equal to a run without drafts; (4) greedy text with and without drafts
token for token, at least 300 tokens short and at 1200, on the card. If bit equality is not reachable for a kernel, stop and report: near-equal best tokens could then flip.

## 7. Open
- No k-row kernel has run on a card. The simulator is about 5 % too fast in absolute time (its author); here small differences of large times are used. The high column takes the k-row kernels
  10 % slower than simulated with the one-row kernels unchanged: 323 instead of 194 us per further row for the five products.
- Experts decide now. Accepted lengths exist for short positions only, none at 1200, and for two texts.
- The choice of the 16 experts per row (lane split changes it) is in no figure here.
- Early hand-over of the first draft token (MEASURED by draft: 348 us before the end of the three-token step, 364 long): the verify step cannot start before the last token used is known and the
  cards are busy until then, so the use is reading the Engram rows of the first token ahead, up to about 200 us per round, once draft's host word exists. Not contained in the tables.

## 8. Dense products of k rows: built and simulated
Branch hy41/ffn-rows, ops/kernels/vj_hy41_rows.hip + _abi.hpp, probe tools/hy41_rows_probe.cpp, simulation work/rows/sim3.log (real weights of layers 14 and 9, activations of four texts,
base and k rows in one run). All times ESTIMATE (simulator), us per step, slowest share of card 0:
| product | one row | k=1 | k=2 | k=3 | k=4 | per further row, k = 4 | rule before |
|---|---|---|---|---|---|---|---|
| out | 857 | 889 | 914 | 950 | 996 | 46 | 274 |
| gate + q_a + kv_a (+ index_k), one launch | 1144 | 1165 | 1175 | 1217 | 1287 | 48 | 386 |
| ffn_in, products only | 723 | 844 | 853 | 871 | 900 | 59 | 130 |
| ffn_out | 576 | 577 | 603 | 635 | 699 | 41 | 130 |
| sum | 3300 | 3475 | 3544 | 3673 | 3881 | 194 | 920 |
With the other products (348, still by the rule) 542 us per further row; target 650, before 1268. The bare kernel times of the same run give 161 instead of 194; ffn_in's one-row figure varied
between 688 and 795 us over three runs, so read single products as +-20 us.
Bits: every row of every k-row launch equals the one-row kernel on the same activations, 0 differing values, nothing written outside, one-row kernels <= 1.7e-7 against double.
Registers and waves read from the objects (work/rows/regs.txt), no spills:
| kernel | lanes | VGPR k = 1/2/3/4 | waves per SIMD k = 4 |
|---|---|---|---|
| rows_q8s16 (out, window), q8s8 (out, sparse), q8s4, q8s8a (attention input) | 1024, 512, 256, 512 | 59/28/30/32 | 8 |
| rows_lane12 (ffn_in) | 768 | 42/46/50/54 | 4 |
| rows_lane8 (ffn_out) | 512 | 41/43/45/48 | 5 |
How: (1) a weight is converted once, then k fused multiply-adds from the converted register. (2) Activations of all rows sit in scalar registers in two buffers, 64 matrix rows use each value,
so there is no second read per weight. (3) ffn_in and ffn_out: one output row per lane; the 16-lane exchange of the one-row kernel becomes a sum inside the lane with the same chains and the
same tree. That took them from 3.5 to 4.2 us per layer and further row to about 1 to 1.4. (4) gate, q_a and kv_a have the same input and share one launch, which fills the units: q_a+kv_a alone has
25 groups and cost 4 us per further row.
Where the rest goes: at k = 4 arithmetic keeps the units busy for 44 to 65 %, the weight reads for 60 to 83 %; the further rows hide behind the reads.
Conditions: gate + q_a + kv_a in one launch has the order of q8s_in8 = q8s_in_sub8 (lane q8, 8 parts). The one-row step must use that order for all three, or plain and verify steps differ in the
last bit. For q_a+kv_a that is q8's sub8 kernel; the window gate still uses q8s_in4 today. In q8s_in4's order and as a launch of its own (rows_q8s4) q_a+kv_a(+index_k) costs 170 us per further row; together with the gate all three cost 48.
ffn_in is without the choice of the experts, ffn_out without its cells order: the sites after it stay their own launch.
