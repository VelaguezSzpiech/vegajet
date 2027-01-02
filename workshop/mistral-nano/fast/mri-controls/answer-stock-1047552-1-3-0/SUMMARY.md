# Nano fast · controls · M 3 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.8555 ms, submit through join 11.6184 ms.
DERIVED scaling factor 0.908445 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2586.20 | 0.00 | 2586.20 |
| exchange mix | 807.39 | 0.00 | 807.39 |
| ffn up | 917.31 | 206.23 | 711.08 |
| stage1 routing | 608.37 | 0.00 | 608.37 |
| combined projections | 1263.03 | 714.81 | 548.22 |
| recur lanes large | 524.21 | 0.00 | 524.21 |
| collapse | 521.16 | 0.00 | 521.16 |
| attention | 464.32 | 0.00 | 464.32 |
| expert down | 860.01 | 422.58 | 437.42 |
| tile2d | 317.52 | 0.00 | 317.52 |
| host | 237.08 | 0.00 | 237.08 |
| norm3072 | 207.96 | 0.00 | 207.96 |
| expert up | 508.62 | 308.06 | 200.56 |
| latent down | 347.75 | 171.82 | 175.93 |
| open projections | 428.90 | 279.17 | 149.72 |
| attention output | 248.33 | 108.57 | 139.76 |
| ep | 125.37 | 0.00 | 125.37 |
| stage2 expert up | 213.08 | 114.41 | 98.67 |
| index projection | 88.26 | 15.51 | 72.75 |
| vocabulary | 403.02 | 330.91 | 72.11 |
| ffn down | 124.24 | 62.04 | 62.20 |
| group | 35.57 | 0.00 | 35.57 |
| embedding open | 17.81 | 0.00 | 17.81 |
