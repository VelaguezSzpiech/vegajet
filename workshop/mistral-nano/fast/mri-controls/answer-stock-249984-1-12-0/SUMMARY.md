# Nano fast · controls · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.9776 ms, submit through join 15.6904 ms.
DERIVED scaling factor 0.912653 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1551.76 | 0.00 | 1551.76 |
| recur lanes large | 1501.46 | 0.00 | 1501.46 |
| stage1 routing | 1405.23 | 0.00 | 1405.23 |
| ffn up | 1164.22 | 204.66 | 959.56 |
| index | 956.24 | 0.00 | 956.24 |
| combined projections | 1648.65 | 714.81 | 933.84 |
| expert down | 2080.70 | 1241.02 | 839.68 |
| collapse | 567.74 | 0.00 | 567.74 |
| tile2d | 387.51 | 0.00 | 387.51 |
| full chunk | 382.26 | 0.00 | 382.26 |
| host | 287.16 | 0.00 | 287.16 |
| expert up | 1159.58 | 880.54 | 279.04 |
| latent down | 446.10 | 171.94 | 274.17 |
| open projections | 523.35 | 279.17 | 244.18 |
| norm3072 | 200.13 | 0.00 | 200.13 |
| attention output | 265.69 | 108.57 | 157.12 |
| ep | 133.83 | 0.00 | 133.83 |
| vocabulary | 460.67 | 330.91 | 129.76 |
| stage2 expert up | 484.73 | 360.49 | 124.24 |
| ffn down | 137.85 | 62.04 | 75.81 |
| index projection | 86.70 | 15.51 | 71.19 |
| attention | 66.15 | 0.00 | 66.15 |
| embedding open | 42.68 | 0.00 | 42.68 |
| group | 37.16 | 0.00 | 37.16 |
