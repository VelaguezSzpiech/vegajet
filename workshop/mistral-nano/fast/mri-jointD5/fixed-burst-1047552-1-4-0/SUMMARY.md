# Nano fast · jointD5 · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.1085 ms, submit through join 10.9432 ms.
DERIVED scaling factor 0.902336 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1573.81 | 0.00 | 1573.81 |
| exchange mix | 934.42 | 0.00 | 934.42 |
| stage1 routing | 721.51 | 0.00 | 721.51 |
| ffn up | 898.27 | 204.66 | 693.61 |
| recur lanes large | 568.24 | 0.00 | 568.24 |
| combined projections | 1224.94 | 714.81 | 510.13 |
| attention | 484.07 | 0.00 | 484.07 |
| collapse | 443.84 | 0.00 | 443.84 |
| expert down | 930.45 | 521.52 | 408.94 |
| tile2d | 312.05 | 0.00 | 312.05 |
| norm3072 | 216.16 | 0.00 | 216.16 |
| expert up | 579.49 | 373.46 | 206.03 |
| open projections | 458.50 | 279.17 | 179.32 |
| latent down | 350.91 | 172.79 | 178.13 |
| host | 165.27 | 0.00 | 165.27 |
| attention output | 246.12 | 108.57 | 137.55 |
| ep | 128.16 | 0.00 | 128.16 |
| stage2 expert up | 256.28 | 147.85 | 108.42 |
| index projection | 84.54 | 15.51 | 69.03 |
| ffn down | 121.18 | 62.04 | 59.14 |
| vocabulary | 390.03 | 330.91 | 59.11 |
| embedding open | 20.24 | 0.00 | 20.24 |
