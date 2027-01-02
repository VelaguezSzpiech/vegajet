# Nano fast · idx2b · M 3 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.5770 ms, submit through join 9.3056 ms.
DERIVED scaling factor 0.894545 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 801.55 | 0.00 | 801.55 |
| ffn up | 896.83 | 205.62 | 691.21 |
| stage1 routing | 597.52 | 0.00 | 597.52 |
| combined projections | 1247.60 | 713.84 | 533.76 |
| recur lanes large | 528.07 | 0.00 | 528.07 |
| collapse | 515.58 | 0.00 | 515.58 |
| attention | 450.46 | 0.00 | 450.46 |
| expert down | 841.73 | 442.39 | 399.35 |
| index | 384.94 | 0.00 | 384.94 |
| tile2d | 314.81 | 0.00 | 314.81 |
| host | 271.44 | 0.00 | 271.44 |
| norm3072 | 204.71 | 0.00 | 204.71 |
| expert up | 508.28 | 320.11 | 188.17 |
| latent down | 340.11 | 171.82 | 168.29 |
| open projections | 422.44 | 279.17 | 143.27 |
| attention output | 244.85 | 108.57 | 136.29 |
| ep | 125.99 | 0.00 | 125.99 |
| stage2 expert up | 218.02 | 122.28 | 95.74 |
| index projection | 88.74 | 15.51 | 73.23 |
| vocabulary | 398.61 | 330.91 | 67.70 |
| ffn down | 121.12 | 62.04 | 59.08 |
| group | 35.89 | 0.00 | 35.89 |
| embedding open | 17.71 | 0.00 | 17.71 |
