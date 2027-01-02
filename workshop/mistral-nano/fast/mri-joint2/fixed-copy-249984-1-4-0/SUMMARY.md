# Nano fast · joint2 · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.9406 ms, submit through join 10.7617 ms.
DERIVED scaling factor 0.899015 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1227.31 | 0.00 | 1227.31 |
| exchange mix | 866.88 | 0.00 | 866.88 |
| ffn up | 911.70 | 204.66 | 707.04 |
| stage1 routing | 689.32 | 0.00 | 689.32 |
| recur lanes large | 632.45 | 0.00 | 632.45 |
| combined projections | 1268.23 | 714.81 | 553.42 |
| collapse | 530.08 | 0.00 | 530.08 |
| attention | 471.25 | 0.00 | 471.25 |
| expert down | 981.83 | 544.26 | 437.57 |
| tile2d | 316.57 | 0.00 | 316.57 |
| expert up | 592.28 | 386.93 | 205.36 |
| norm3072 | 204.26 | 0.00 | 204.26 |
| host | 178.94 | 0.00 | 178.94 |
| open projections | 452.70 | 279.17 | 173.52 |
| latent down | 336.87 | 171.94 | 164.93 |
| attention output | 250.67 | 108.57 | 142.10 |
| ep | 128.64 | 0.00 | 128.64 |
| stage2 expert up | 252.86 | 153.78 | 99.08 |
| index projection | 85.36 | 15.51 | 69.85 |
| ffn down | 120.00 | 62.04 | 57.96 |
| vocabulary | 385.50 | 330.91 | 54.58 |
| group | 36.78 | 0.00 | 36.78 |
| embedding open | 20.16 | 0.00 | 20.16 |
