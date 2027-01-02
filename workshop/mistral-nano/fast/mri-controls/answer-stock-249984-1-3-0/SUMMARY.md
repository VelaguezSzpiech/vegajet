# Nano fast · controls · M 3 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.5991 ms, submit through join 9.2889 ms.
DERIVED scaling factor 0.895835 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 778.66 | 0.00 | 778.66 |
| ffn up | 905.26 | 205.50 | 699.76 |
| stage1 routing | 597.06 | 0.00 | 597.06 |
| combined projections | 1250.01 | 714.81 | 535.20 |
| recur lanes large | 516.43 | 0.00 | 516.43 |
| collapse | 511.88 | 0.00 | 511.88 |
| attention | 452.04 | 0.00 | 452.04 |
| expert down | 845.63 | 442.39 | 403.25 |
| index | 392.48 | 0.00 | 392.48 |
| tile2d | 313.69 | 0.00 | 313.69 |
| host | 310.23 | 0.00 | 310.23 |
| norm3072 | 204.18 | 0.00 | 204.18 |
| expert up | 508.08 | 319.67 | 188.41 |
| latent down | 337.55 | 172.06 | 165.49 |
| open projections | 423.91 | 279.17 | 144.73 |
| attention output | 246.64 | 108.57 | 138.07 |
| ep | 124.38 | 0.00 | 124.38 |
| stage2 expert up | 215.72 | 122.28 | 93.44 |
| vocabulary | 405.63 | 330.91 | 74.72 |
| index projection | 86.29 | 15.51 | 70.78 |
| ffn down | 120.62 | 62.04 | 58.58 |
| group | 35.19 | 0.00 | 35.19 |
| embedding open | 17.56 | 0.00 | 17.56 |
