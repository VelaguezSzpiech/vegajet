# Nano fast · controls · M 16 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 18.7764 ms, submit through join 18.4912 ms.
DERIVED scaling factor 0.927042 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 1975.01 | 0.00 | 1975.01 |
| row mix | 1910.49 | 0.00 | 1910.49 |
| stage1 routing | 1775.40 | 0.00 | 1775.40 |
| expert down | 2712.56 | 1453.51 | 1259.06 |
| index | 1124.39 | 0.00 | 1124.39 |
| ffn up | 1279.58 | 204.53 | 1075.04 |
| combined projections | 1779.81 | 714.81 | 1065.00 |
| collapse | 627.72 | 0.00 | 627.72 |
| full chunk | 492.52 | 0.00 | 492.52 |
| tile2d | 365.51 | 0.00 | 365.51 |
| expert up | 1388.34 | 1030.17 | 358.17 |
| latent down | 465.15 | 172.18 | 292.97 |
| host | 285.19 | 0.00 | 285.19 |
| open projections | 508.98 | 279.17 | 229.81 |
| norm3072 | 199.35 | 0.00 | 199.35 |
| vocabulary | 504.31 | 330.91 | 173.40 |
| attention output | 265.06 | 108.57 | 156.49 |
| stage2 expert up | 575.36 | 423.34 | 152.02 |
| ep | 137.57 | 0.00 | 137.57 |
| ffn down | 148.70 | 62.04 | 86.66 |
| attention | 76.39 | 0.00 | 76.39 |
| index projection | 85.14 | 15.51 | 69.63 |
| embedding open | 57.07 | 0.00 | 57.07 |
| group | 36.82 | 0.00 | 36.82 |
