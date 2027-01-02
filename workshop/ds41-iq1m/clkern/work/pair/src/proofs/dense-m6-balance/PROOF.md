# Six-row dense kernels: a multiple of 60 groups

MEASURED in the step (clstep tl16a, card 0, six rows): o_a 49.3 us with 192 groups, shared gate/up 41.1 with 192, o_b and shared Down 40.8 (mean) with 320.
On 60 CUs that is 3.2, 3.2 and 5.33 groups per CU: the fullest CU runs 4, 4 and 6 groups = 16, 16 and 24 waves, an even spread needs 12.8, 12.8 and 21.3.
The loop is limited by ALU and LDS of a CU (diag1.log), so time follows the waves on the fullest CU.

Change: the same waves (row units) are spread over 240, 240 and 360 groups, larger groups first. A wave without a unit still stages activations for its group.
No arithmetic, order or layout changes: results are equal bit for bit. Shapes that gain nothing (q_b 768, qa_kv 224 groups) keep the plain grid.

Forecast (DERIVED, launch cost of 5.8 us per kernel not scaled, half of the ideal gain lost to extra staging and uneven dispatch):
o_a 49.3 -> 44.3, gate/up 41.1 -> 37.2, o_b 58.9 -> 55.9, shared Down 22.6 -> 21.6: 12.9 us per layer, 0.52 ms per six-row step.
Coverage and bounds: tests/test_iq_dense_balance.cpp, 5559 shapes.

## Card result: REFUTED (r4c, one card, 2026-12-24 23:09)
MEASURED, bits equal. Chain of the six shapes plus one empty launch, six rows: 250.6 us shipped, 257.7 us balanced (+7.1; forecast -12.9). Two rows: 170.6 against 174.6.
o_a 49.3 -> 50.2, gate/up 38.1 -> 40.0, o_b 53.7 -> 55.8, shared Down 20.1 -> 21.3. The probe also balanced q_b (54.7 -> 56.7) and qa_kv (37.3 -> 41.1), which the engine would not.
The model was wrong: time does not follow the number of waves on the fullest CU. The cause was not examined. Code removed; it is in commit 79836de2.
