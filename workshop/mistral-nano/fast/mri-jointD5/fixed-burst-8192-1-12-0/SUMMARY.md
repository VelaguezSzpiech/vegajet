# Nano fast · jointD5 · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.2243 ms, submit through join 15.0102 ms.
DERIVED scaling factor 0.922468 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1583.52 | 0.00 | 1583.52 |
| recur lanes large | 1557.43 | 0.00 | 1557.43 |
| stage1 routing | 1413.81 | 0.00 | 1413.81 |
| ffn up | 1185.81 | 204.53 | 981.28 |
| combined projections | 1658.75 | 714.81 | 943.93 |
| expert down | 2021.40 | 1133.83 | 887.56 |
| collapse | 580.64 | 0.00 | 580.64 |
| tile2d | 386.44 | 0.00 | 386.44 |
| full chunk | 368.95 | 0.00 | 368.95 |
| expert up | 1100.50 | 807.54 | 292.97 |
| index | 274.05 | 0.00 | 274.05 |
| latent down | 442.80 | 172.18 | 270.62 |
| open projections | 526.36 | 279.17 | 247.19 |
| host | 214.04 | 0.00 | 214.04 |
| norm3072 | 211.26 | 0.00 | 211.26 |
| attention output | 267.92 | 108.57 | 159.35 |
| vocabulary | 477.65 | 330.91 | 146.74 |
| stage2 expert up | 455.29 | 326.29 | 129.00 |
| ep | 128.20 | 0.00 | 128.20 |
| ffn down | 138.21 | 62.04 | 76.17 |
| index projection | 88.79 | 15.51 | 73.28 |
| attention | 62.06 | 0.00 | 62.06 |
| embedding open | 42.83 | 0.00 | 42.83 |
| group | 37.54 | 0.00 | 37.54 |
