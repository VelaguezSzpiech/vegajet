# Where the time really is (12-25 10:45, real weights, base of 06:00 = arm ...+beside+split_r2@card@send@site@ahead, synth/work/cards/real24trace.log)
MEASURED us per token in two windows: positions 8 to 27 and 1090 to 1119, stamp overhead removed. Floor = weight bytes this card reads / 862 GB/s, DERIVED. Without stamps this load ran 7834 us (short) and 8419 us (long window) on the cards.
**The trace is one change older than today's base (10:34: @lines, @two, +lin).** The columns "today" and "after GuS64" are therefore DERIVED, not traced: lin -262 (MEASURED in bundle1 on the whole step, together with a new code list, booked fully on the small attention products); GuS64 -277 (MEASURED on one card alone, balance gu_s64_v4b, times layers per format; not yet run in the step). @lines and @two together -51 to -59 on new tokens (MEASURED), not booked in the table.
Tables per block: synth/work/blocks/real24-8.txt, real24-1090.txt; per layer the .tsv beside them. Older ranking: synth/work/blocks/GAPS-REAL-0600.md.

| rank after GuS64 | block | launches | step at 1090 | floor | GAP at 1090 | (gap at 8) | gap today | gap after GuS64 | owner |
|---|---|---|---|---|---|---|---|---|---|
| 1 | sites, with close and head site | 85 | 1179 | 38 | 1141 | (1148) | 1141 | 1141 | open: plain and plain2 race |
| 2 | experts: gate/up 630, down 362 | 82 | 1768 | 776 | 992 | (987) | 992 | 715 (353 + 362) | balance |
| 3 | attention core with gate and index_store | 42 | 1432 | 788 | 643 | (107) | 643 | 643 | attn |
| 4 | ffn_first + ffn_in (router, choice, routed_down, shared gate/up) | 82 | 817 | 289 | 528 | (531) | 528 | 528 | split |
| 5 | q_a+kv_a(+index_k) and out | 84 | 1381 | 1029 | 354 | (352) | 354 | 354 | split |
| 6 | small attention products: query_norm, k_b, values, q_b | 168 | 1073 | 480 | 593 | (549) | 331 | 331 | attn (lin done) |
| 7 | ffn_out | 41 | 492 | 318 | 174 | (174) | 174 | 174 | plain |
| 8 | engram, head, begin, inputs, act, argmax, dense layer | 20 | 484 | 312 | 171 | (170) | 171 | 171 | plain |
| | sum | 604 | 8626 | 4029 | 4596 | (4018) | 4334 | 4057 | |

## The three largest gaps, and my proposal who takes which
1. **Sites, 1141 us, open to plain and plain2 (RACE.md).** 80 mixing sites at 13.5 us each, almost no weights. About 170 of it is skew (one card leaves later than the others), 126 is launches; the rest is the exchange over PCIe and the finish. @lines took only 8 to 52 us (new and given tokens), so fewer bytes are nearly exhausted. The next step must REMOVE exchanges or run work beside them, not speed one up.
   Per site (1090, MEASURED): ffn side median 13.3 us, attention side 12.1; card 1 (x8 slot) ends last at 57 of 80. The attention sites of the four Engram layers 1, 11, 21, 31 cost 24.4 to 25.3 us each, twice the others, because they are left out of the four-part form: about 50 us in all, a small block for a bundle.
2. **Attention core, 643 us, attn, long context only.** From 8 to 1090 it grows by 537 us. The cache bytes behind that are about 38 us (DERIVED: 512 rows x 30 layers and about 1100 rows x 12 layers, 1152 bytes each), so about 500 us are arithmetic and order of reads, not memory. Per layer at 1090: window 34.6 us against 22.0 floor, sparse 32.9 against 10.7. Sparse is the first target.
3. **Experts down, 362 us, balance.** 15.8 us a layer against 7.0. It is the only expert part that GuS64 does not touch; the same 64-row tiles are the obvious candidate. Gate/up keeps 353 after GuS64.
Next in line: ffn_in, 293 us for 41 launches WITHOUT any weight bytes (7.1 us each): choice of the experts plus shared part. split.

## What the sums say
- FLOOR 4029 us = 248 tok/s with today's split. 4.0 ms cannot be reached with it even at gap zero; matrices still read whole on every card (q_a, kv_a, routed_up/out) must be split, or a draft must carry several tokens per step.
- LAUNCHES: 604 per step at 1.6 us = 966 us. That is inside the gaps above, not on top.
- NEW against GIVEN tokens, real24b, one load, same positions 31 to 139 (MEASURED): 8108 against 7851 us = 257 us, all of it waiting for the Engram rows of layer 1. Over 109 steps the step grows 1.31 us per us of idle card (correlation 0.80) and meets 7866 at idle 0. So of the old 306 us about 58 are position and 248 waiting, restart cost included. With @two it is still 226 to 234 us in bundle1 against prompt tokens at 1 to 30, position included.
- TODAY'S BASE (10:34), MEASURED twice (real26a, c): new tokens 7838 / 7825 us, 1200 given tokens 8136 / 8149 (old base 8358).
- GuS64 in the whole step, MEASURED twice (real26b, d): new tokens 7538 / 7547, 1200 given 7875 / 7899, so -250 to -300 as booked above. NOT in the base: it fails the nudge rule on the text code; the owner decides.
