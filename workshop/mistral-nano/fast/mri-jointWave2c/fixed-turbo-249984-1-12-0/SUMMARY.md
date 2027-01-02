# Nano fast · jointWave2c · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.2272 ms, submit through join 15.0025 ms.
DERIVED scaling factor 0.934224 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2476.79 | 0.00 | 2476.79 |
| row mix i8 | 1230.85 | 0.00 | 1230.85 |
| combined projections | 1677.12 | 714.81 | 962.31 |
| ffn up | 1112.62 | 204.53 | 908.09 |
| expert down | 1911.66 | 1133.07 | 778.59 |
| recur lanes large | 776.22 | 0.00 | 776.22 |
| collapse | 581.01 | 0.00 | 581.01 |
| stage1 routing | 421.58 | 0.00 | 421.58 |
| tile2d | 396.90 | 0.00 | 396.90 |
| full chunk | 390.07 | 0.00 | 390.07 |
| expert up | 1116.20 | 808.30 | 307.90 |
| latent down | 451.28 | 172.06 | 279.22 |
| open projections | 531.56 | 279.17 | 252.39 |
| host | 224.71 | 0.00 | 224.71 |
| norm3072 | 216.28 | 0.00 | 216.28 |
| attention output | 269.13 | 108.57 | 160.56 |
| vocabulary | 475.96 | 330.91 | 145.04 |
| stage2 expert up | 461.82 | 324.77 | 137.04 |
| ep | 130.84 | 0.00 | 130.84 |
| ffn down | 137.88 | 62.04 | 75.84 |
| index projection | 89.06 | 15.51 | 73.55 |
| attention | 65.50 | 0.00 | 65.50 |
| embedding open | 44.18 | 0.00 | 44.18 |
| group | 38.00 | 0.00 | 38.00 |
