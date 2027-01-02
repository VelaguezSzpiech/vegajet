# Nano fast · joint2 · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.1291 ms, submit through join 14.9559 ms.
DERIVED scaling factor 0.925001 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 1563.23 | 0.00 | 1563.23 |
| row mix | 1534.95 | 0.00 | 1534.95 |
| stage1 routing | 1415.44 | 0.00 | 1415.44 |
| ffn up | 1188.02 | 204.53 | 983.49 |
| combined projections | 1651.32 | 713.84 | 937.48 |
| expert down | 2012.42 | 1133.83 | 878.59 |
| collapse | 581.90 | 0.00 | 581.90 |
| tile2d | 387.19 | 0.00 | 387.19 |
| full chunk | 368.31 | 0.00 | 368.31 |
| expert up | 1109.10 | 807.54 | 301.56 |
| index | 276.34 | 0.00 | 276.34 |
| latent down | 431.19 | 172.79 | 258.40 |
| open projections | 522.61 | 279.17 | 243.44 |
| norm3072 | 211.43 | 0.00 | 211.43 |
| host | 173.15 | 0.00 | 173.15 |
| attention output | 269.42 | 108.57 | 160.85 |
| vocabulary | 472.66 | 330.91 | 141.75 |
| ep | 133.51 | 0.00 | 133.51 |
| stage2 expert up | 458.42 | 326.29 | 132.12 |
| ffn down | 137.07 | 62.04 | 75.03 |
| index projection | 89.31 | 15.51 | 73.80 |
| attention | 61.46 | 0.00 | 61.46 |
| embedding open | 42.96 | 0.00 | 42.96 |
| group | 37.67 | 0.00 | 37.67 |
