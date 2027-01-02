# hy41-exp-row1
Price before the first card run, per launch and card (DERIVED, us).

| kernel | MB | layers | read floor | VALU | LDS | forecast |
|---|---:|---:|---:|---:|---:|---:|
| gu23 | 13.37 | 12 | 15.9 | 9.5 | 7.7 | 21.7 |
| down23 | 6.68 | 23 | 8.0 | 5.0 | 3.9 | 12.8 |
| gu21 | 10.81 | 11 | 12.9 | 14.2 | 7.1 | 20.8 |
| down21 | 5.41 | 11 | 6.4 | 7.4 | 3.6 | 12.7 |

Forecast = max(read / 0.9, VALU / 0.85) + 4 us fixed. IQ3_S is at the limit of the vector units, IQ4_XS at that of the memory.
Refuted if relL2 > 1e-6 or a kernel is more than 25 % above its forecast.
