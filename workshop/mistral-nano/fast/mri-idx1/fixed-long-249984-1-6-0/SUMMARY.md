# Nano fast · idx1 · M 6 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.0673 ms, submit through join 11.7302 ms.
DERIVED scaling factor 0.910112 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1114.96 | 0.00 | 1114.96 |
| recur lanes large | 875.16 | 0.00 | 875.16 |
| stage1 routing | 874.58 | 0.00 | 874.58 |
| ffn up | 984.41 | 205.75 | 778.67 |
| combined projections | 1405.18 | 710.94 | 694.24 |
| index | 650.80 | 0.00 | 650.80 |
| collapse | 543.92 | 0.00 | 543.92 |
| expert down | 1232.07 | 729.52 | 502.55 |
| attention | 497.54 | 0.00 | 497.54 |
| tile2d | 359.09 | 0.00 | 359.09 |
| host | 337.04 | 0.00 | 337.04 |
| expert up | 754.56 | 524.28 | 230.27 |
| norm3072 | 206.67 | 0.00 | 206.67 |
| open projections | 481.78 | 279.17 | 202.60 |
| latent down | 361.90 | 172.55 | 189.35 |
| attention output | 250.28 | 108.57 | 141.71 |
| ep | 132.18 | 0.00 | 132.18 |
| stage2 expert up | 316.72 | 205.81 | 110.91 |
| vocabulary | 409.11 | 330.91 | 78.20 |
| index projection | 92.25 | 15.51 | 76.74 |
| ffn down | 124.65 | 62.04 | 62.61 |
| group | 36.44 | 0.00 | 36.44 |
| embedding open | 25.96 | 0.00 | 25.96 |
