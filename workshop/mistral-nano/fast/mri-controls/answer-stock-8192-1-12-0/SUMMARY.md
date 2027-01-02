# Nano fast · controls · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.2047 ms, submit through join 14.9451 ms.
DERIVED scaling factor 0.917285 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1534.84 | 0.00 | 1534.84 |
| recur lanes large | 1508.20 | 0.00 | 1508.20 |
| stage1 routing | 1410.20 | 0.00 | 1410.20 |
| combined projections | 1651.63 | 714.81 | 936.81 |
| ffn up | 1139.60 | 204.53 | 935.06 |
| expert down | 2069.91 | 1222.30 | 847.61 |
| collapse | 565.93 | 0.00 | 565.93 |
| tile2d | 387.24 | 0.00 | 387.24 |
| full chunk | 367.54 | 0.00 | 367.54 |
| expert up | 1153.39 | 867.19 | 286.21 |
| latent down | 443.05 | 171.58 | 271.47 |
| index | 269.65 | 0.00 | 269.65 |
| host | 259.64 | 0.00 | 259.64 |
| open projections | 527.92 | 279.17 | 248.74 |
| norm3072 | 202.83 | 0.00 | 202.83 |
| attention output | 265.87 | 108.57 | 157.30 |
| vocabulary | 468.11 | 330.91 | 137.20 |
| ep | 131.80 | 0.00 | 131.80 |
| stage2 expert up | 481.39 | 355.11 | 126.28 |
| ffn down | 138.18 | 62.04 | 76.14 |
| index projection | 86.11 | 15.51 | 70.61 |
| attention | 61.68 | 0.00 | 61.68 |
| embedding open | 42.89 | 0.00 | 42.89 |
| group | 37.13 | 0.00 | 37.13 |
