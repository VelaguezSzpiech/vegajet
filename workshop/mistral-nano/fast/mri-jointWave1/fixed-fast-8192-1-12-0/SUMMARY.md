# Nano fast · jointWave1 · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.2985 ms, submit through join 13.1094 ms.
DERIVED scaling factor 0.926799 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1579.43 | 0.00 | 1579.43 |
| combined projections | 1664.12 | 714.81 | 949.31 |
| expert down | 2005.30 | 1133.83 | 871.46 |
| ffn up | 1068.45 | 204.53 | 863.92 |
| recur lanes large | 759.56 | 0.00 | 759.56 |
| collapse | 577.56 | 0.00 | 577.56 |
| stage1 routing | 428.70 | 0.00 | 428.70 |
| tile2d | 396.09 | 0.00 | 396.09 |
| full chunk | 368.51 | 0.00 | 368.51 |
| expert up | 1106.17 | 807.54 | 298.63 |
| index | 276.24 | 0.00 | 276.24 |
| latent down | 444.74 | 172.42 | 272.32 |
| open projections | 521.36 | 279.17 | 242.18 |
| norm3072 | 214.34 | 0.00 | 214.34 |
| host | 189.17 | 0.00 | 189.17 |
| attention output | 266.76 | 108.57 | 158.19 |
| vocabulary | 467.12 | 330.91 | 136.21 |
| ep | 135.56 | 0.00 | 135.56 |
| stage2 expert up | 458.30 | 326.29 | 132.00 |
| ffn down | 139.44 | 62.04 | 77.40 |
| index projection | 88.14 | 15.51 | 72.64 |
| attention | 62.19 | 0.00 | 62.19 |
| embedding open | 43.63 | 0.00 | 43.63 |
| group | 37.68 | 0.00 | 37.68 |
