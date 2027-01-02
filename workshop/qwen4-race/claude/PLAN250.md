# Route to 250 tok/s raw, one chat on three cards (claude lane, 2026-12-22)

Status: DERIVED from the gate's sealed byte tables (qwen4_35b_a3b_udq4kxl_tp3, 3x_mi50_gfx906) and measured launch times.
Not proved: the gate has no measured baseline for this model yet, and `prove` only knows DS41 workloads. A card run decides.

Reproduce: `python3 claude/work/plan250.py`

## Result
```
slowest card 0.375, reading limit 1.86 ms per token
A  as today, only split      raw  6.55 ms  153 tok/s   4 rows  9.48 ms   8 rows 13.06 ms   612 tok/s   32 rows 29.17 ms  1097 tok/s
B  + fast short products     raw  4.88 ms  205 tok/s   4 rows  6.48 ms   8 rows  8.45 ms   947 tok/s   32 rows 17.34 ms  1846 tok/s
C  + stages started ahead    raw  4.07 ms  246 tok/s   4 rows  5.64 ms   8 rows  7.57 ms  1056 tok/s   32 rows 16.26 ms  1969 tok/s
D  + mix weights in L2       raw  3.68 ms  272 tok/s   4 rows  5.25 ms   8 rows  7.19 ms  1113 tok/s   32 rows 15.87 ms  2017 tok/s
E  + head packed to 6 bit    raw  3.63 ms  275 tok/s   4 rows  5.20 ms   8 rows  7.14 ms  1121 tok/s   32 rows 15.82 ms  2023 tok/s

B  + fast short products     MTP 1: 1.86 tokens per step,  5.81 ms,  321 tok/s
B  + fast short products     MTP 2: 2.57 tokens per step,  6.72 ms,  382 tok/s
B  + fast short products     MTP 3: 3.20 tokens per step,  7.63 ms,  420 tok/s
D  + mix weights in L2       MTP 1: 1.86 tokens per step,  4.56 ms,  408 tok/s
D  + mix weights in L2       MTP 2: 2.57 tokens per step,  5.44 ms,  472 tok/s
D  + mix weights in L2       MTP 3: 3.20 tokens per step,  6.29 ms,  508 tok/s
250 tok/s holds for bw from 0.54 to 0.80
250 tok/s holds for floor from 0.50 to 3.00
250 tok/s holds for join from 2.00 to 13.69
```

## Steps, each needed
| Step | What it does | Source of the number | State |
|---|---|---|---|
| Split over three cards | 1.49 instead of 3.25 GB per token and card | gate byte table, DERIVED | to build |
| Fast short products | 350 -> 650 GB/s | 350 MEASURED, 650 ASSUMED | kernels written, emulator and strict gate pass, card timing waits |
| Merged launches (exchange + residual + norm; router + choice) | two launches fewer per layer | launch floor 4.1 us MEASURED | written, not tested |
| Stages started ahead | next stage loads its weights while it waits for the one before: 4.1 -> 2.3 us | ASSUMED | to build |
| Mix weights brought into the 4 MB L2 during exchanges | saves up to 7 us per mix | ASSUMED share 0.7 | to build |

## What would refute it
Short products below the first limit above, a dependent stage above the second, or an exchange above the third.
Nano's exchange took 9.8 us (MEASURED there); the gate's own figure is 12 us.

## Limits
MTP rows use the acceptance of one 96-token chat on one card. Prefill in chunks of 64 or more rows stays off until the owner clears it,
so 32 rows per chunk are shown. The rows for 8 and 32 use the gate's SYNTHETIC expert overlap.

## Update 12:08: first assumption tested on a card
MEASURED (card 1, synthetic weights, median of 48 chained launches, `work/bench/kernels1_card1_1201.log`): 12288 x 2048 in 27.8 us
(930 GB/s, above the gate's 840 GB/s figure for this card, so that figure is too low or the timestamps leave part of the launch out; to
be settled by whole-step times), output product 19.8, mix down 5.0, mix up 10.9, delta network 18.9, router 5.3, choice 11.2 us.

Per layer on the slowest card (12 of 32 heads), us. Shares are DERIVED as 4.1 + 0.375 x (measured - 4.1):
| delta-network half | us | expert half | us |
|---|---|---|---|
| mix down + up (whole on each card) | 15.9 | mix down + up | 15.9 |
| q, k, v, z product | 13.0 | router + choice, merged (ESTIMATE) | 8.0 |
| delta network | 9.7 | experts up | 8.9 |
| output product | 10.0 | experts down | 7.4 |
| exchange + residual + norm (Nano's 9.8) | 9.8 | exchange + residual + norm | 9.8 |
| sum | 58.4 | sum | 50.0 |

40 x 108.4 us + 0.3 ms (head, embedding, n-gram) = 4.64 ms = about 216 tok/s with every stage waiting for the one before.
Stages started ahead (4.1 -> 2.3 us, ASSUMED, 10 per layer): 3.92 ms = about 255 tok/s. That step is therefore required, and the margin
is only 2 %. Next levers: mix up (10.9 us, twice per layer), the exchange, weights fetched into the L2 during exchanges.

## Layout of the split (claude lane; tools/qwen4/q4_split.hpp)
| Part | Split | Kernel change |
|---|---|---|
| Residual, mixes, router, choice | whole on every card, equal bits | q4_join, q4_route (written, emulator and strict gate pass) |
| Delta network | key heads 6/5/5, each with its two value heads | head count as an argument instead of 16 |
| Output products | columns of the card's heads, partial sums joined by q4_join | none; padded to 2048 columns |
| Sparse attention | query heads 8/4/4, keys and values on every card | grid only |
| Experts and shared expert | hidden values 192/160/160: rows of gate and up, columns of down | group count as an argument |
| Output head | vocabulary in thirds, the host takes the best of three | none |
MTP uses the same split: rows 2..4 of a step go through the same launches. Order of work: this split with one launch per stage and
equality against one card in the emulator, then on cards; then stages started ahead; then weights fetched into the L2.
