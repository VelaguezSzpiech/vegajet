# Nano fast · jointPathC · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 14.1705 ms, submit through join 13.9957 ms.
DERIVED scaling factor 0.933215 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2047.03 | 0.00 | 2047.03 |
| row mix i8 | 1223.92 | 0.00 | 1223.92 |
| combined projections | 1673.52 | 714.81 | 958.70 |
| ffn up | 1071.11 | 204.53 | 866.57 |
| recur lanes large | 721.28 | 0.00 | 721.28 |
| expert down | 1667.33 | 1090.69 | 576.65 |
| stage1 routing | 539.52 | 0.00 | 539.52 |
| collapse | 400.08 | 0.00 | 400.08 |
| tile2d | 396.08 | 0.00 | 396.08 |
| full chunk | 392.14 | 0.00 | 392.14 |
| latent down | 450.06 | 172.67 | 277.39 |
| norm3072 | 261.81 | 0.00 | 261.81 |
| open projections | 533.05 | 279.17 | 253.88 |
| expert up | 975.16 | 785.02 | 190.14 |
| host | 174.81 | 0.00 | 174.81 |
| attention output | 268.06 | 108.57 | 159.49 |
| collapse ep | 150.41 | 0.00 | 150.41 |
| vocabulary | 474.94 | 330.91 | 144.03 |
| stage2 expert up | 404.74 | 305.67 | 99.07 |
| ffn down | 140.52 | 62.04 | 78.48 |
| index projection | 89.94 | 15.51 | 74.43 |
| attention | 70.45 | 0.00 | 70.45 |
| embedding open | 44.56 | 0.00 | 44.56 |
