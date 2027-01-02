# hy41_split_q
Claim, numbers and limits: proof.json. 180 us per step is a forecast (DERIVED, with an ESTIMATE for the longer collecting launch).
Alone it is below the 200 us that card_gate.py asks for, so a speed run needs a second proof beside it. The first run (one step, `-m exact`) claims no speed.
The first build (68a83205) was refuted on the bits: three cache values per card rounded once instead of twice. The corrected build (31c9de90) is identical on the cards: 382 dump records of one step, 0 of 1591585 values differ (splitq_bits3).

REFUTED as built (splitq_trace1, MEASURED 2026-12-25, stamped steps, slowest card, measuring kernels, not paired): the launch with the tiles saves 1.4 us (window) and 1.1 us (sparse) a layer, the collecting launch costs
4.0 and 4.3 us more, k_b behind it 1.8 and 1.6 us more. Whole step 9564 us today, 9750 us with split_q. Do not use this proof for a speed run. Correctness holds: 1045 steps, 0 of 3135 best logits differ.
