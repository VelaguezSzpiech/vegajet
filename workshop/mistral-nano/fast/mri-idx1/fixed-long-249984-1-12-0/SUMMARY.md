# Nano fast · idx1 · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 16.0407 ms, submit through join 15.7397 ms.
DERIVED scaling factor 0.911901 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1546.40 | 0.00 | 1546.40 |
| recur lanes large | 1521.20 | 0.00 | 1521.20 |
| stage1 routing | 1416.55 | 0.00 | 1416.55 |
| ffn up | 1176.86 | 204.66 | 972.21 |
| index | 939.66 | 0.00 | 939.66 |
| combined projections | 1647.44 | 714.81 | 932.63 |
| expert down | 2076.76 | 1241.02 | 835.74 |
| collapse | 593.68 | 0.00 | 593.68 |
| tile2d | 385.92 | 0.00 | 385.92 |
| full chunk | 380.85 | 0.00 | 380.85 |
| host | 301.04 | 0.00 | 301.04 |
| expert up | 1163.37 | 879.84 | 283.53 |
| latent down | 441.87 | 171.70 | 270.17 |
| open projections | 522.37 | 279.17 | 243.20 |
| norm3072 | 208.13 | 0.00 | 208.13 |
| attention output | 264.31 | 108.57 | 155.74 |
| vocabulary | 467.00 | 330.91 | 136.09 |
| ep | 131.09 | 0.00 | 131.09 |
| stage2 expert up | 483.78 | 360.49 | 123.30 |
| ffn down | 136.68 | 62.04 | 74.64 |
| index projection | 88.71 | 15.51 | 73.20 |
| attention | 65.51 | 0.00 | 65.51 |
| embedding open | 42.82 | 0.00 | 42.82 |
| group | 38.74 | 0.00 | 38.74 |
