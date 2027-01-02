# Nano fast · joint2 · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.9195 ms, submit through join 9.7495 ms.
DERIVED scaling factor 0.899503 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 895.92 | 0.00 | 895.92 |
| stage1 routing | 689.61 | 0.00 | 689.61 |
| ffn up | 886.87 | 204.53 | 682.34 |
| recur lanes large | 633.08 | 0.00 | 633.08 |
| combined projections | 1272.74 | 713.84 | 558.89 |
| collapse | 532.43 | 0.00 | 532.43 |
| attention | 461.31 | 0.00 | 461.31 |
| expert down | 986.68 | 543.83 | 442.85 |
| tile2d | 316.28 | 0.00 | 316.28 |
| index | 215.87 | 0.00 | 215.87 |
| norm3072 | 202.50 | 0.00 | 202.50 |
| expert up | 588.19 | 386.25 | 201.94 |
| open projections | 450.33 | 279.17 | 171.15 |
| host | 170.06 | 0.00 | 170.06 |
| latent down | 331.98 | 171.82 | 160.16 |
| attention output | 251.86 | 108.57 | 143.29 |
| ep | 129.71 | 0.00 | 129.71 |
| stage2 expert up | 253.76 | 155.73 | 98.03 |
| index projection | 85.43 | 15.51 | 69.92 |
| ffn down | 122.84 | 62.04 | 60.80 |
| vocabulary | 385.16 | 330.91 | 54.24 |
| group | 36.51 | 0.00 | 36.51 |
| embedding open | 20.44 | 0.00 | 20.44 |
