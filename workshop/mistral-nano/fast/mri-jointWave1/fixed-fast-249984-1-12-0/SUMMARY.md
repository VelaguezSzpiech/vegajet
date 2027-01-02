# Nano fast · jointWave1 · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.5849 ms, submit through join 15.3368 ms.
DERIVED scaling factor 0.925718 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2460.32 | 0.00 | 2460.32 |
| row mix | 1577.45 | 0.00 | 1577.45 |
| combined projections | 1661.39 | 714.81 | 946.58 |
| expert down | 2006.49 | 1132.75 | 873.74 |
| ffn up | 1077.07 | 204.78 | 872.29 |
| recur lanes large | 760.05 | 0.00 | 760.05 |
| collapse | 580.83 | 0.00 | 580.83 |
| stage1 routing | 431.01 | 0.00 | 431.01 |
| tile2d | 395.73 | 0.00 | 395.73 |
| full chunk | 386.01 | 0.00 | 386.01 |
| expert up | 1103.78 | 805.09 | 298.69 |
| latent down | 448.41 | 172.79 | 275.62 |
| host | 248.10 | 0.00 | 248.10 |
| open projections | 518.45 | 279.17 | 239.28 |
| norm3072 | 214.54 | 0.00 | 214.54 |
| attention output | 267.89 | 108.57 | 159.32 |
| vocabulary | 477.15 | 330.91 | 146.24 |
| ep | 136.04 | 0.00 | 136.04 |
| stage2 expert up | 459.54 | 326.46 | 133.08 |
| ffn down | 138.82 | 62.04 | 76.78 |
| index projection | 88.51 | 15.51 | 73.00 |
| attention | 65.17 | 0.00 | 65.17 |
| embedding open | 44.21 | 0.00 | 44.21 |
| group | 37.92 | 0.00 | 37.92 |
