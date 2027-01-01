# Nano fast · idx1 · M 24 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 27.9907 ms, submit through join 27.7357 ms.
DERIVED scaling factor 0.949840 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 4225.95 | 0.00 | 4225.95 |
| recur lanes large | 3005.86 | 0.00 | 3005.86 |
| row mix | 2662.93 | 0.00 | 2662.93 |
| stage1 routing | 2607.08 | 0.00 | 2607.08 |
| expert down | 3744.35 | 1752.77 | 1991.57 |
| combined projections | 2630.68 | 714.81 | 1915.86 |
| ffn up | 1506.22 | 204.66 | 1301.56 |
| collapse | 810.97 | 0.00 | 810.97 |
| expert up | 1905.27 | 1260.40 | 644.86 |
| full chunk | 615.76 | 0.00 | 615.76 |
| tile2d | 381.99 | 0.00 | 381.99 |
| latent down | 512.91 | 172.42 | 340.49 |
| open projections | 614.77 | 279.17 | 335.60 |
| vocabulary | 612.11 | 330.91 | 281.20 |
| stage2 expert up | 760.44 | 492.37 | 268.07 |
| host | 255.01 | 0.00 | 255.01 |
| norm3072 | 220.51 | 0.00 | 220.51 |
| attention output | 292.21 | 108.57 | 183.64 |
| ep | 136.21 | 0.00 | 136.21 |
| ffn down | 182.71 | 62.04 | 120.67 |
| attention | 94.49 | 0.00 | 94.49 |
| index projection | 96.28 | 15.51 | 80.77 |
| embedding open | 79.90 | 0.00 | 79.90 |
| group | 36.09 | 0.00 | 36.09 |
