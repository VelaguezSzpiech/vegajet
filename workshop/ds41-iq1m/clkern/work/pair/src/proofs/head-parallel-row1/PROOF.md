# Output head: logits of all cards at once, one-row kernel for one row

MEASURED (clstep tl16a, clmri a.tsv, position 16): the head phase takes 2306 us at six rows and 813 us at one row, its kernel only 563 / 407 us.
Rest: after all cards are idle the host fetches the logits card by card, 3 x (195 us copy packet + about 250 us of host copies into a fresh buffer, page faults included).
One row uses the six-row kernel for the head (43 k x 5120 per card, 407 us) and two hash projections (25600 rows, 113 us each).

Change
1. Each card copies its logits to its own part of a host buffer at the end of its own batch; the copies overlap. One host copy per row into a buffer that stays allocated.
2. One row: vj_ds41_iq1m_dense_q5k_row1_f32 for these matrices, 320 lanes, at most 51 rows per group (1024 partial sums), groups a multiple of 60.

Forecast (DERIVED)
- Six rows: 2306 -> 34 (x up) + 563 + 200 + about 250 (3.1 MB host copy) = 1050 us, saved 1250 us.
- One row, copies: 813 -> 407 + 40 + 60 + 34 = 540, saved 270 us.
- One row, kernel: 75 VALU per 16 lanes x 4 blocks gives 167 us ALU, reads 152 MB / 842 GB/s = 180 us; expected 260 us for the head (-147) and 70 us per hash projection (-86).
- One row together: 500 us per step.
Rounding: copies change no bit. The one-row kernel is the one that already computes every other one-row Q5_K product (relL2 about 1e-7 against FP64).
Memory: tests/test_iq_head_row1.cpp proves coverage and bounds for all shapes; the logit buffer holds 6 rows per card, page-aligned parts.

## Card result (clkern/work/cards/ab3-k2-p16.log, position 16, 41 repetitions, --no-fallback, VJ_IQ_EXACT=1 PASS for one and six rows)
Head phase 813 -> 472 us at one row, 2306 -> 1452 us at six rows. Whole step of the merged branch 14.04 and 35.69 ms (26c75802: 15.23 and 38.61; other merged lanes included).
Forecast was 1050 us at six rows (saved 854 instead of 1250, 32 % off). Corrected model: the single-thread host copy of 3.1 MB runs at 4.7 GB/s = 655 us, not 250.
Second step: the copy runs on six threads. Forecast 1452 -> about 950 us at six rows, 472 -> about 400 us at one row.
