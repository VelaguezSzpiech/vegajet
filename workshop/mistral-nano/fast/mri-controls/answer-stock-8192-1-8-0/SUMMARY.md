# Nano fast · controls · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.0306 ms, submit through join 12.7180 ms.
DERIVED scaling factor 0.915893 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1304.09 | 0.00 | 1304.09 |
| recur lanes large | 1055.70 | 0.00 | 1055.70 |
| stage1 routing | 1033.79 | 0.00 | 1033.79 |
| attention | 804.01 | 0.00 | 804.01 |
| combined projections | 1478.95 | 714.81 | 764.13 |
| ffn up | 939.34 | 205.02 | 734.32 |
| expert down | 1518.88 | 910.66 | 608.22 |
| collapse | 534.92 | 0.00 | 534.92 |
| tile2d | 375.44 | 0.00 | 375.44 |
| host | 312.63 | 0.00 | 312.63 |
| expert up | 908.53 | 647.41 | 261.12 |
| index | 244.10 | 0.00 | 244.10 |
| norm3072 | 201.72 | 0.00 | 201.72 |
| open projections | 479.31 | 279.17 | 200.13 |
| latent down | 370.31 | 171.45 | 198.86 |
| attention output | 251.80 | 108.57 | 143.23 |
| ep | 129.87 | 0.00 | 129.87 |
| stage2 expert up | 379.47 | 262.47 | 117.00 |
| vocabulary | 427.69 | 330.91 | 96.77 |
| index projection | 84.89 | 15.51 | 69.38 |
| ffn down | 127.16 | 62.04 | 65.12 |
| group | 36.01 | 0.00 | 36.01 |
| embedding open | 32.02 | 0.00 | 32.02 |
