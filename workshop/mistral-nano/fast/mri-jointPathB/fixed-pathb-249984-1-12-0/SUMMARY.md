# Nano fast · jointPathB · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 14.3463 ms, submit through join 14.1523 ms.
DERIVED scaling factor 0.927496 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1594.17 | 0.00 | 1594.17 |
| index | 1461.31 | 0.00 | 1461.31 |
| combined projections | 1663.69 | 714.81 | 948.88 |
| expert down | 1994.81 | 1132.75 | 862.06 |
| ffn up | 1042.10 | 204.53 | 837.56 |
| recur lanes large | 772.96 | 0.00 | 772.96 |
| stage1 routing | 416.67 | 0.00 | 416.67 |
| collapse | 397.99 | 0.00 | 397.99 |
| tile2d | 394.01 | 0.00 | 394.01 |
| full chunk | 385.36 | 0.00 | 385.36 |
| expert up | 1106.69 | 806.29 | 300.40 |
| latent down | 453.34 | 171.33 | 282.00 |
| open projections | 530.24 | 279.17 | 251.07 |
| norm3072 | 212.11 | 0.00 | 212.11 |
| host | 194.00 | 0.00 | 194.00 |
| attention output | 267.65 | 108.57 | 159.08 |
| vocabulary | 476.08 | 330.91 | 145.16 |
| collapse ep | 144.86 | 0.00 | 144.86 |
| stage2 expert up | 460.35 | 326.46 | 133.89 |
| ffn down | 138.95 | 62.04 | 76.91 |
| index projection | 91.15 | 15.51 | 75.64 |
| attention | 66.12 | 0.00 | 66.12 |
| embedding open | 43.86 | 0.00 | 43.86 |
| group | 37.83 | 0.00 | 37.83 |
