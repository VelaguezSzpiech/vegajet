# Nano fast · controls · M 2 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.6235 ms, submit through join 8.3103 ms.
DERIVED scaling factor 0.878958 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 691.67 | 0.00 | 691.67 |
| ffn up | 809.10 | 205.99 | 603.11 |
| collapse | 515.32 | 0.00 | 515.32 |
| stage1 routing | 505.93 | 0.00 | 505.93 |
| attention | 448.48 | 0.00 | 448.48 |
| combined projections | 1158.40 | 712.88 | 445.52 |
| recur lanes large | 404.71 | 0.00 | 404.71 |
| index | 371.20 | 0.00 | 371.20 |
| host | 313.20 | 0.00 | 313.20 |
| tile2d | 282.81 | 0.00 | 282.81 |
| expert down | 604.27 | 323.92 | 280.34 |
| norm3072 | 205.32 | 0.00 | 205.32 |
| expert up | 411.99 | 233.42 | 178.56 |
| latent down | 325.78 | 172.79 | 152.99 |
| attention output | 244.07 | 108.57 | 135.50 |
| ep | 128.26 | 0.00 | 128.26 |
| open projections | 403.58 | 279.17 | 124.41 |
| stage2 expert up | 177.58 | 91.08 | 86.51 |
| index projection | 82.45 | 15.51 | 66.94 |
| ffn down | 117.01 | 62.04 | 54.97 |
| vocabulary | 372.33 | 330.91 | 41.41 |
| group | 35.62 | 0.00 | 35.62 |
| embedding open | 14.49 | 0.00 | 14.49 |
