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
