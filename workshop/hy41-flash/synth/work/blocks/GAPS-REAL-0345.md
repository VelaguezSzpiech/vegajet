# Where the time really is (12-25 03:45, real weights, arm q8s+units+iq2+beside@lean@site, short text; table synth/work/blocks/beside.txt)
Stamp overhead removed. floor = bytes this card reads / 862 GB/s. MEASURED us per token, DERIVED floors. Step without stamps 8507 us on the cards, token to token 8884 us. The table before (03:20) is synth/work/blocks/GAPS-REAL-0320.md.
beside still needs the nudge control (job real16trace) before it counts as accepted.

| rank | block | launches | step | floor | above floor | owner |
|---|---|---|---|---|---|---|
| 1 | sites, with close and head site | 85 | 1295 | 39 | 1256 | ffn (@join in the next run) |
| 2 | experts, both products | 82 | 1747 | 776 | 971 | balance |
| 3 | small attention products: query_norm, q_b, k_b, values | 168 | 1194 | 480 | 714 | attn |
| 4 | ffn_in | 41 | 1186 | 547 | 639 | ffn |
| 5 | q_a+kv_a(+index_k) and out | 84 | 1389 | 1028 | 361 | q8, split |
| 6 | ffn_out | 41 | 482 | 318 | 165 | ffn (@join) |
| 7 | attention core with gate (and index_store) | 42 | 892 | 788 | 103 | attn, done |
| 8 | engram (3 launches in 4 layers), head, begin, act, argmax, dense layer | 19 | 489 | 312 | 177 | open |

- LAUNCHES PER LAYER: 13 in window and in sparse layers (13.4 on average, 562 stamped blocks; 567 launches with the status copy and the head parts). At 1.6 us each they cost about 0.9 ms. @join makes 489 (11.6). 250 tok/s needs about four per layer.
- MEASURED gain of beside (real16speed, paired in one load): long text 9493 -> 8992 us on the cards, token to token 9875 -> 9382. Short 8768 -> 8512 and 8799 -> 8502, token to token 9113 -> 8882 and 9166 -> 8884.
- Outside the cards: recording 300 us and table rows 77 us per token with known next tokens. With NEW tokens about 1300 us, because the Engram rows are read from the disk before the step (case a of real15best; cold reads alone 960 to 1000 us). Branch hy41/synth-ahead hides them behind the first layers, waits for review.
- LIMIT: the sum of all floors is 4288 us = 233 tok/s, because router, routed_down, routed_up, q_a and kv_a are read completely on every card. With every matrix split evenly it would be 3560 us. 4.00 ms therefore needs split reads whose exchange costs less than the reading saved. Router + routed_down: 5.4 MB less per card = 6.2 us per layer, against one more exchange of 2.7 to 4.8 us and its launch.
- NEW 03:25, lane split: with q_a, kv_a, router, routed_down and routed_up split over the cards the floor falls to 3713 us = 269 tok/s (DERIVED, split/work/DESIGN.md).
