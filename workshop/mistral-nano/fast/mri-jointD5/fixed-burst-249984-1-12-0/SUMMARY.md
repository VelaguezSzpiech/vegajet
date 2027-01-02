# Nano fast · jointD5 · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 17.5328 ms, submit through join 17.2862 ms.
DERIVED scaling factor 0.928269 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2461.83 | 0.00 | 2461.83 |
| row mix | 1580.67 | 0.00 | 1580.67 |
| recur lanes large | 1566.26 | 0.00 | 1566.26 |
| stage1 routing | 1425.78 | 0.00 | 1425.78 |
| ffn up | 1194.06 | 204.53 | 989.53 |
| combined projections | 1668.72 | 714.81 | 953.90 |
| expert down | 2035.46 | 1132.75 | 902.71 |
| collapse | 582.62 | 0.00 | 582.62 |
| tile2d | 388.56 | 0.00 | 388.56 |
| full chunk | 385.86 | 0.00 | 385.86 |
| expert up | 1104.16 | 806.29 | 297.87 |
| latent down | 444.38 | 172.06 | 272.32 |
| host | 246.59 | 0.00 | 246.59 |
| open projections | 524.82 | 279.17 | 245.64 |
| norm3072 | 212.96 | 0.00 | 212.96 |
| attention output | 266.13 | 108.57 | 157.56 |
| vocabulary | 480.83 | 330.91 | 149.92 |
| stage2 expert up | 459.43 | 326.46 | 132.97 |
| ep | 128.24 | 0.00 | 128.24 |
| ffn down | 138.91 | 62.04 | 76.87 |
| index projection | 89.82 | 15.51 | 74.31 |
| attention | 65.51 | 0.00 | 65.51 |
| embedding open | 43.28 | 0.00 | 43.28 |
| group | 37.91 | 0.00 | 37.91 |
