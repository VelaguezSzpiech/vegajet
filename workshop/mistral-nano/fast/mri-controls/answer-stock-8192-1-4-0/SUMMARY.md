# Nano fast · controls · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.0917 ms, submit through join 9.7568 ms.
DERIVED scaling factor 0.895235 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 903.65 | 0.00 | 903.65 |
| ffn up | 902.54 | 205.38 | 697.16 |
| stage1 routing | 682.24 | 0.00 | 682.24 |
| recur lanes large | 626.77 | 0.00 | 626.77 |
| combined projections | 1272.95 | 714.81 | 558.14 |
| collapse | 532.81 | 0.00 | 532.81 |
| attention | 463.84 | 0.00 | 463.84 |
| expert down | 975.84 | 554.90 | 420.95 |
| host | 334.95 | 0.00 | 334.95 |
| tile2d | 313.55 | 0.00 | 313.55 |
| index | 215.93 | 0.00 | 215.93 |
| norm3072 | 203.08 | 0.00 | 203.08 |
| expert up | 599.13 | 399.40 | 199.73 |
| open projections | 457.50 | 279.17 | 178.33 |
| latent down | 331.45 | 172.06 | 159.39 |
| attention output | 249.45 | 108.57 | 140.88 |
| ep | 126.98 | 0.00 | 126.98 |
| stage2 expert up | 251.85 | 155.12 | 96.73 |
| index projection | 82.29 | 15.51 | 66.78 |
| ffn down | 122.11 | 62.04 | 60.07 |
| vocabulary | 385.74 | 330.91 | 54.83 |
| group | 36.53 | 0.00 | 36.53 |
| embedding open | 20.55 | 0.00 | 20.55 |
