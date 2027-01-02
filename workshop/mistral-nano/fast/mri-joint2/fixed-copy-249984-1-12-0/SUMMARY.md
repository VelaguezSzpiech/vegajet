# Nano fast · joint2 · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 17.3815 ms, submit through join 17.2047 ms.
DERIVED scaling factor 0.926136 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2458.51 | 0.00 | 2458.51 |
| recur lanes large | 1565.17 | 0.00 | 1565.17 |
| row mix | 1555.40 | 0.00 | 1555.40 |
| stage1 routing | 1416.00 | 0.00 | 1416.00 |
| ffn up | 1193.76 | 204.53 | 989.23 |
| combined projections | 1654.65 | 714.81 | 939.83 |
| expert down | 2021.46 | 1132.75 | 888.71 |
| collapse | 585.40 | 0.00 | 585.40 |
| tile2d | 387.82 | 0.00 | 387.82 |
| full chunk | 386.85 | 0.00 | 386.85 |
| expert up | 1106.81 | 806.29 | 300.52 |
| latent down | 437.54 | 172.79 | 264.76 |
| open projections | 519.07 | 279.17 | 239.89 |
| norm3072 | 211.02 | 0.00 | 211.02 |
| host | 176.85 | 0.00 | 176.85 |
| attention output | 267.33 | 108.57 | 158.76 |
| vocabulary | 470.55 | 330.91 | 139.64 |
| stage2 expert up | 460.77 | 326.46 | 134.31 |
| ep | 133.76 | 0.00 | 133.76 |
| ffn down | 137.12 | 62.04 | 75.08 |
| index projection | 89.53 | 15.51 | 74.02 |
| attention | 65.39 | 0.00 | 65.39 |
| embedding open | 43.19 | 0.00 | 43.19 |
| group | 37.59 | 0.00 | 37.59 |
