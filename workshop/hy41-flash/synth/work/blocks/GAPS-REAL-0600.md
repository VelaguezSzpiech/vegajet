**BASE SINCE 06:00 (real23speed, MEASURED, paired twice, exact): ...+beside+split_r2@card@send@site3@ahead: NEW tokens 8166 us = 122.5 tok/s, 1200 tokens 8362 us = 119.6 tok/s. The table below is still the arm before (8620 us).**

# Where the time really is (12-25 04:55, real weights, best arm q8s+units+iq2+beside@card@site@ahead, synth/work/cards/real19trace2.log)
Two windows of positions: 8 to 27 (step 8293 us on the cards) and 1090 to 1119 (8880 us). Stamp overhead removed. MEASURED us per token, DERIVED floors.
floor = weight bytes this card reads / 862 GB/s. THE FLOOR LEAVES OUT THE CACHE BYTES THAT ATTENTION READS: attend+gate and attend+gate+index_store grow much between the two windows at the same floor. So the gap of the row "attention core" at 1090 is partly real reading.
Tables per block: synth/work/blocks/best-8.txt, best-1090.txt; per layer: the .tsv beside them. Older rankings: synth/work/blocks/GAPS-REAL-0320.md, GAPS-REAL-0345.md.
THE CODE LIST MATTERS: a --code-list made for more kernels than the arm runs cost 169 us (short) and 184 us (at 1100), MEASURED in separate loads (real19trace against real19trace2). Make the list for exactly your arm: tools/hy41_arm_list.cpp, then tools/hy41_icache.py MOD LIST --emit FILE.

| rank | block | launches | step at 1090 | floor | GAP at 1090 | step at 8 | gap at 8 | owner |
|---|---|---|---|---|---|---|---|---|
| 1 | sites, with close and head site | 85 | 1455 | 39 | 1416 | 1429 | 1390 | synth |
| 2 | experts, both products | 82 | 1748 | 776 | 972 | 1744 | 968 | balance |
| 3 | attention core with gate (and index_store) | 42 | 1416 | 788 | 628 | 880 | 92 | attn |
| 4 | ffn_in | 41 | 1167 | 547 | 620 | 1157 | 610 | split (split_r) |
| 5 | small attention products: query_norm, q_b, k_b, values | 168 | 1025 | 480 | 545 | 1009 | 529 | attn (since 05:40) |
| 6 | q_a+kv_a(+index_k) and out | 84 | 1366 | 1028 | 338 | 1391 | 363 | q8, split |
| 7 | engram, head, begin, inputs, act, argmax, dense layer | 20 | 483 | 312 | 170 | 484 | 172 | open |
| 8 | ffn_out | 41 | 464 | 318 | 146 | 468 | 150 | open |
| | sum | 563 | 9124 | 4288 | 4836 | 8561 | 4274 | |

- NEWER THAN THE TABLE, 05:33: @send (vj_hy41_site4_send, bit equal) takes 152 us off the step at short context (8306 -> 8154 us on the cards, one round, MEASURED), nearly all of it from rank 1. What is left there is mostly the link to and from card 1 (x8 slot). Clock table of one site: synth/work/TRIALS.md, real20sites.
- LAUNCHES PER LAYER: 13 in window and in sparse layers, 563 per step. At 1.6 us each about 0.9 ms. 250 tok/s needs about four per layer. But joining DEPENDENT launches lost every time on the real model (@join: 78 fewer launches, 243 to 298 us slower); independent ones in one launch won (beside).
- Token to token, MEASURED by ffn's ahead_speed (paired, the right code list): given tokens short 8351 us, 1200 tokens 8860; NEW tokens 8642 us = 115.7 tok/s (before @next/@ahead 9571 to 9802).
- LIMIT: the sum of all floors is 4288 us = 233 tok/s, because router, routed_down, routed_up, q_a and kv_a are read completely on every card. With every matrix split evenly it would be 3560 us. 4.00 ms therefore needs split reads whose exchange costs less than the reading saved. Router + routed_down: 5.4 MB less per card = 6.2 us per layer, against one more exchange of 2.7 to 4.8 us and its launch.
- NEW 03:25, lane split: with q_a, kv_a, router, routed_down and routed_up split over the cards the floor falls to 3713 us = 269 tok/s (DERIVED, split/work/DESIGN.md).
- LONG CONTEXT, 05:37, longfast1 (varied seed, two rounds, MEASURED, accuracy NOT yet checked): on the cards 17.8 ms at 200000 and 36.2 ms at 1000000 (before 57.0 and 75.6 with plain kernels and a seed with ties).
- LONG CONTEXT TRACE, 05:40, position 200000: index_scan 6.4 of 19.2 ms per step (stamps), 534 us per sparse layer against a floor of about 13: serial loads in the striped branch. Owner attn. It is the largest single gap of all.
