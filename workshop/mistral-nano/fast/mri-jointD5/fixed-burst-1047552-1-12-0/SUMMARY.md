# Nano fast · jointD5 · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 18.6561 ms, submit through join 18.4519 ms.
DERIVED scaling factor 0.932355 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3591.75 | 0.00 | 3591.75 |
| row mix | 1591.11 | 0.00 | 1591.11 |
| recur lanes large | 1572.71 | 0.00 | 1572.71 |
| stage1 routing | 1432.03 | 0.00 | 1432.03 |
| ffn up | 1218.03 | 204.53 | 1013.49 |
| combined projections | 1680.96 | 714.81 | 966.15 |
| expert down | 2013.14 | 1096.00 | 917.14 |
| collapse | 581.28 | 0.00 | 581.28 |
| full chunk | 393.18 | 0.00 | 393.18 |
| tile2d | 388.36 | 0.00 | 388.36 |
| expert up | 1100.23 | 787.62 | 312.61 |
| latent down | 448.64 | 172.06 | 276.58 |
| open projections | 527.80 | 279.17 | 248.63 |
| norm3072 | 214.75 | 0.00 | 214.75 |
| host | 204.19 | 0.00 | 204.19 |
| attention output | 265.88 | 108.57 | 157.31 |
| vocabulary | 476.32 | 330.91 | 145.41 |
| stage2 expert up | 447.95 | 308.38 | 139.57 |
| ep | 127.40 | 0.00 | 127.40 |
| ffn down | 139.26 | 62.04 | 77.22 |
| index projection | 89.83 | 15.51 | 74.32 |
| attention | 69.83 | 0.00 | 69.83 |
| embedding open | 43.46 | 0.00 | 43.46 |
| group | 38.03 | 0.00 | 38.03 |
