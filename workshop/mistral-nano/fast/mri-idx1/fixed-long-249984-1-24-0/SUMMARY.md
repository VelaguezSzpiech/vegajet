# Nano fast · idx1 · M 24 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 25.2728 ms, submit through join 24.9699 ms.
DERIVED scaling factor 0.942521 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2989.19 | 0.00 | 2989.19 |
| row mix | 2636.68 | 0.00 | 2636.68 |
| stage1 routing | 2589.71 | 0.00 | 2589.71 |
| expert down | 3774.68 | 1802.60 | 1972.09 |
| combined projections | 2615.16 | 714.81 | 1900.34 |
| index | 1461.62 | 0.00 | 1461.62 |
| ffn up | 1520.74 | 204.66 | 1316.08 |
| collapse | 841.56 | 0.00 | 841.56 |
| expert up | 1907.44 | 1280.10 | 627.33 |
| full chunk | 608.30 | 0.00 | 608.30 |
| tile2d | 382.96 | 0.00 | 382.96 |
| latent down | 511.41 | 172.67 | 338.75 |
| open projections | 611.05 | 279.17 | 331.88 |
| host | 302.87 | 0.00 | 302.87 |
| stage2 expert up | 785.65 | 522.49 | 263.15 |
| vocabulary | 590.62 | 330.91 | 259.71 |
| norm3072 | 221.27 | 0.00 | 221.27 |
| attention output | 294.44 | 108.57 | 185.88 |
| ep | 139.61 | 0.00 | 139.61 |
| ffn down | 181.08 | 62.04 | 119.04 |
| attention | 94.93 | 0.00 | 94.93 |
| index projection | 96.36 | 15.51 | 80.85 |
| embedding open | 78.42 | 0.00 | 78.42 |
| group | 37.06 | 0.00 | 37.06 |
