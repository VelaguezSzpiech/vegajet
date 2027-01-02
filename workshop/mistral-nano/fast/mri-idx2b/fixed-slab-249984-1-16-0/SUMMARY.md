# Nano fast · idx2b · M 16 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 18.7757 ms, submit through join 18.5251 ms.
DERIVED scaling factor 0.928293 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 1981.01 | 0.00 | 1981.01 |
| row mix | 1885.47 | 0.00 | 1885.47 |
| stage1 routing | 1791.98 | 0.00 | 1791.98 |
| expert down | 2711.25 | 1453.51 | 1257.74 |
| index | 1138.90 | 0.00 | 1138.90 |
| ffn up | 1270.13 | 204.78 | 1065.35 |
| combined projections | 1779.17 | 713.84 | 1065.32 |
| collapse | 629.57 | 0.00 | 629.57 |
| full chunk | 489.02 | 0.00 | 489.02 |
| tile2d | 379.26 | 0.00 | 379.26 |
| expert up | 1387.87 | 1030.17 | 357.70 |
| latent down | 462.92 | 172.30 | 290.62 |
| host | 250.65 | 0.00 | 250.65 |
| open projections | 508.11 | 279.17 | 228.94 |
| norm3072 | 209.27 | 0.00 | 209.27 |
| vocabulary | 512.83 | 330.91 | 181.91 |
| stage2 expert up | 577.25 | 423.34 | 153.91 |
| attention output | 261.82 | 108.57 | 153.25 |
| ep | 140.62 | 0.00 | 140.62 |
| ffn down | 149.72 | 62.04 | 87.68 |
| attention | 78.20 | 0.00 | 78.20 |
| index projection | 86.15 | 15.51 | 70.64 |
| embedding open | 56.25 | 0.00 | 56.25 |
| group | 38.28 | 0.00 | 38.28 |
