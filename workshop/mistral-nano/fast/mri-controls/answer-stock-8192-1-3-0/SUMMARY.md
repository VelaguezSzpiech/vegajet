# Nano fast · controls · M 3 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.4513 ms, submit through join 9.1136 ms.
DERIVED scaling factor 0.899442 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 785.14 | 0.00 | 785.14 |
| ffn up | 910.74 | 205.50 | 705.24 |
| stage1 routing | 595.79 | 0.00 | 595.79 |
| combined projections | 1254.90 | 714.81 | 540.09 |
| recur lanes large | 520.96 | 0.00 | 520.96 |
| collapse | 516.03 | 0.00 | 516.03 |
| attention | 448.97 | 0.00 | 448.97 |
| expert down | 841.63 | 437.34 | 404.29 |
| host | 337.69 | 0.00 | 337.69 |
| tile2d | 313.55 | 0.00 | 313.55 |
| index | 212.52 | 0.00 | 212.52 |
| norm3072 | 205.40 | 0.00 | 205.40 |
| expert up | 503.83 | 313.43 | 190.40 |
| latent down | 333.26 | 171.58 | 161.69 |
| open projections | 425.11 | 279.17 | 145.94 |
| attention output | 246.27 | 108.57 | 137.70 |
| ep | 124.81 | 0.00 | 124.81 |
| stage2 expert up | 219.68 | 123.91 | 95.77 |
| index projection | 86.42 | 15.51 | 70.91 |
| vocabulary | 393.42 | 330.91 | 62.50 |
| ffn down | 121.89 | 62.04 | 59.85 |
| group | 35.55 | 0.00 | 35.55 |
| embedding open | 17.77 | 0.00 | 17.77 |
