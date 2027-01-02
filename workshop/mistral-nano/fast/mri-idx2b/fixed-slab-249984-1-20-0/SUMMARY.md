# Nano fast · idx2b · M 20 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 22.2416 ms, submit through join 21.9592 ms.
DERIVED scaling factor 0.932990 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2474.33 | 0.00 | 2474.33 |
| stage1 routing | 2178.34 | 0.00 | 2178.34 |
| row mix | 2173.90 | 0.00 | 2173.90 |
| expert down | 3271.44 | 1634.56 | 1636.87 |
| combined projections | 2202.19 | 714.81 | 1487.38 |
| ffn up | 1551.49 | 204.90 | 1346.59 |
| index | 1271.89 | 0.00 | 1271.89 |
| collapse | 901.79 | 0.00 | 901.79 |
| expert up | 1706.66 | 1156.36 | 550.30 |
| full chunk | 541.17 | 0.00 | 541.17 |
| tile2d | 363.16 | 0.00 | 363.16 |
| latent down | 463.55 | 170.49 | 293.06 |
| host | 282.34 | 0.00 | 282.34 |
| open projections | 543.90 | 279.17 | 264.72 |
| stage2 expert up | 707.50 | 478.21 | 229.30 |
| norm3072 | 214.55 | 0.00 | 214.55 |
| vocabulary | 538.04 | 330.91 | 207.12 |
| attention output | 278.40 | 108.57 | 169.84 |
| ep | 133.53 | 0.00 | 133.53 |
| ffn down | 161.44 | 62.04 | 99.41 |
| attention | 86.58 | 0.00 | 86.58 |
| index projection | 91.17 | 15.51 | 75.66 |
| embedding open | 67.96 | 0.00 | 67.96 |
| group | 36.24 | 0.00 | 36.24 |
