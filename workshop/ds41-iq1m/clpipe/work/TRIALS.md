# TRIALS clpipe
- early start (clprefill, -27 ms MEASURED): failed because launches of one queue never overlap (ovl1). Dropped, replaced by the second queue.
- last shared strip beside the final exchange: only 13 layers without cold experts, about -12 ms DERIVED. Dropped.
- two tiles in flight: loss, see NOTES. Smaller tiles: 2 x 600 +120..150, 512 +235, 256 +470..500 ms DERIVED.
- side1 (12:20, src ac55c437, build 04), 3 pairs, all arms bit-identical incl. 16 steps after the prompt: base 2,748; last layer -71.3 (-70.1..-74.3); + joined launches -116.6 (-112.4..-118.7); + equal rows + second queue -98.7 (-94.5..-100.9; claimed 190, replay 297). Together 2,460 ms = 487.7 tok/s (base 436.7). fa-3a phases: experts -165, router +84, attention -17, prepare 0. Not separated: 0x40 from 0x80.
- 12-25 13:07 trace2 (fa24.tsv, MEASURED, no gain claimed): router product bf16_5120_k8 2,520 us beside the push of x, 886 alone: cause of the router phase +84 ms. All products alone in the trace keep their times (x0.96 to x1.07), gather beside sums x1.30.
- 12-25 price of 288 MB o_b on card 1 (price/evict.log, DERIVED): 128 of 13,188 experts leave (every expert lies in thirds on all cards, so cards 0 and 2 gain nothing from it). Without a draft (236 slots) one row +26 us prose, +11 code; six rows +141, +58. With a draft (36 slots) one row +41/+12; six rows +252/+73.
- 12-25 product lanes (clrace4 lanes.log, DERIVED upper bound): attention strips as two chains 874 -> 739 ms; expert waves only -41 beyond joined launches.
