# Column-split sum tables for IQ1_S experts (written before the code, 2026-12-24)
Idea: every group of 8 weights is one of 2,048 fixed trit patterns. So for 8 activations build the 2,048 possible sums ONCE
(8 KiB LDS), then each weight group costs one table read and one addition: no decode, no multiply.
New against the refuted 81-entry tables (UPDATE 44/45: 270 of 485 us were builds): there each work group owned ROWS and
rebuilt all tables for 16 to 32 rows. Here each group owns COLUMNS: one table serves all 9,216 gate/up rows (6 experts) of a
token, or all 5,120 Down rows. Builds per launch fall 24 to 70 fold. No index decode either: the table index IS the file's index.
Needs: planar weight order (exact permutation, same bytes) and one sum over the 20 column parts.
Per card, UPDATE 50 costs, 36 slots: gate/up HBM 55 MB = 65 us (40 if shared rows hit L2), LDS 37 us, ALU 38 us; Down HBM 33, LDS 24, ALU 20.
Forecast: gate/up 6 rows 228 -> 75 us, 1 row 40 -> 20; Down 146 -> 45, 1 row 34 -> 17 (incl. the part sum).
Impact: six rows 14 x 153 + 26 x 101 = 4.8 ms; one row 14 x 20 + 26 x 17 = 0.72 ms; prefill the six-row figure per 6 tokens.
Refuted if gate/up at 36 slots stays above 150 us or relL2 against FP64 is above 1e-6.

## Results (added after the measurements)
MEASURED, card 1, synthetic weights, cards/lut-v2-p12.log, relL2 1.0e-7 to 1.7e-7 against FP64 in every case:
| kernel | rows | table kernel | + part sum | forecast | today |
|---|---|---|---|---|---|
| gate/up | 6 | 76.3 us | 82.3 | 75 | 228 |
| Down | 6 | 72.4 | 77.3 | 45 | 146 |
| gate/up | 1 | 25.3 to 31.2 | 35.8 to 35.9 | 20 | 40.2 |
| Down | 1 | 20.9 | 25.8 | 17 | 34 |
| Q1_0 gate/up | 6 | 53.9 | 60.9 | - | ~90 |
Forecast missed for Down at six rows (77 against 45) and for both one-row kernels (latency, not throughput: weights are only
requested after the table is built). Impact with these numbers, DERIVED: six rows 14 x 146 + 26 x 69 = 3.8 ms (forecast 4.8),
one row 14 x 4 + 26 x 8 = 0.27 ms (forecast 0.72).
CPU: permutation exact on 1.9e9 real weights (planar_test.cpp); 3.2e8 addresses of 6,000 random plans inside their buffers (addr.cpp).

## Correction with real weights (card 0, clunlock/work/cards/eng-inline.txt, MEASURED)
Engine kernels, 48 real experts of layer 7, FP64 reference, 43 cases: all pass, relL2 up to 2.5e-7. The synthetic probe above was too fast.
Six rows, 36 distinct slots, with part sum: gate/up 102.2 us (probe 82.3), Down 65.2 us (probe 77.3). One row, six resident: whole chain 67.1 us.
Impact, DERIVED: 14 x 126.3 + 26 x 80.8 = 3.87 ms per six-row step. proof.json holds these numbers. NOT MEASURED in the whole step yet.
