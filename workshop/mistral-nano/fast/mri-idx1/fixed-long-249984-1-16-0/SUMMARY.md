# Nano fast · idx1 · M 16 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 18.8801 ms, submit through join 18.5560 ms.
DERIVED scaling factor 0.930327 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2002.44 | 0.00 | 2002.44 |
| row mix | 1875.69 | 0.00 | 1875.69 |
| stage1 routing | 1807.81 | 0.00 | 1807.81 |
| expert down | 2707.40 | 1453.51 | 1253.89 |
| index | 1136.52 | 0.00 | 1136.52 |
| ffn up | 1303.54 | 204.53 | 1099.00 |
| combined projections | 1786.60 | 714.81 | 1071.79 |
| collapse | 631.80 | 0.00 | 631.80 |
| full chunk | 492.44 | 0.00 | 492.44 |
| tile2d | 363.50 | 0.00 | 363.50 |
| expert up | 1378.30 | 1030.17 | 348.13 |
| host | 324.08 | 0.00 | 324.08 |
| latent down | 457.83 | 172.67 | 285.17 |
| open projections | 510.94 | 279.17 | 231.76 |
| norm3072 | 212.45 | 0.00 | 212.45 |
| vocabulary | 506.36 | 330.91 | 175.44 |
| attention output | 266.63 | 108.57 | 158.06 |
| stage2 expert up | 570.48 | 423.34 | 147.14 |
| ep | 136.61 | 0.00 | 136.61 |
| ffn down | 147.85 | 62.04 | 85.81 |
| attention | 77.40 | 0.00 | 77.40 |
| index projection | 86.74 | 15.51 | 71.23 |
| embedding open | 59.02 | 0.00 | 59.02 |
| group | 37.62 | 0.00 | 37.62 |
