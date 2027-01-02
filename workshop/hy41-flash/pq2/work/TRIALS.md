# Trials of lane pq2
| When | What | Forecast | Result |
|---|---|---|---|
| 25.12. | 22-bit digits (8+8+6) | cost of the 20-bit form | refuted: 30.25 instructions, three digits need 30.31; error 4.5 x on layer 1 |
| 25.12. | 20-bit digits everywhere | 24 instructions | 24.75 as expected, but error 4.7 to 9.0 x the nudge: above the limit |
| 25.12. | sending loop, one wave for many blocks | fewer waves | dropped before any run: loads after a store to another card |
| 25.12. | send waves inside the product launch (ov1) | launch 122 us | refuted: 373 to 379 us against 174 to 176 + 190 us, nothing hidden at 96 rows |
| 25.12. | cache misses explain the product times (scalar_cache.py) | fit | refuted: error left out 14 %, without the term 13 % |
| 25.12. | cold code explains 175 against 120 us | sim fetch 545 | refuted in the simulator: 120.6 us, unchanged |
| 25.12. | Q8 products with two rows per lane (rows2, card 0) | 708 to 530 us per token at 128 rows | refuted: 705 to 865. Bits equal. Weights read and converted twice |
| 25.12. | whole engine, split by rows against whole matrices | 2599 to 2212 us per token | not measured: stopped by order, replay only in part, card run open |
