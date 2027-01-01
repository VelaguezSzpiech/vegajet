# Nano fast · joint2 · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 17.7727 ms, submit through join 17.5802 ms.
DERIVED scaling factor 0.906994 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2409.85 | 0.00 | 2409.85 |
| row mix | 1558.30 | 0.00 | 1558.30 |
| recur lanes large | 1533.09 | 0.00 | 1533.09 |
| ffn up | 1612.07 | 204.53 | 1407.53 |
| stage1 routing | 1395.02 | 0.00 | 1395.02 |
| combined projections | 1834.03 | 714.81 | 1119.21 |
| expert down | 1982.57 | 1132.75 | 849.82 |
| open projections | 669.88 | 279.17 | 390.71 |
| tile2d | 380.82 | 0.00 | 380.82 |
| full chunk | 377.58 | 0.00 | 377.58 |
| collapse | 375.50 | 0.00 | 375.50 |
| expert up | 1084.20 | 806.29 | 277.91 |
| latent down | 426.21 | 172.91 | 253.31 |
| norm3072 | 209.26 | 0.00 | 209.26 |
| host | 192.49 | 0.00 | 192.49 |
| attention output | 262.92 | 108.57 | 154.35 |
| index projection | 150.42 | 15.51 | 134.91 |
| ep | 131.76 | 0.00 | 131.76 |
| vocabulary | 462.59 | 330.91 | 131.68 |
| stage2 expert up | 450.47 | 326.46 | 124.02 |
| ffn down | 130.46 | 62.04 | 68.42 |
| attention | 63.76 | 0.00 | 63.76 |
| embedding open | 42.89 | 0.00 | 42.89 |
| group | 36.57 | 0.00 | 36.57 |
