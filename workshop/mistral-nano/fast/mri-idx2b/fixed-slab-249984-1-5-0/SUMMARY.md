# Nano fast · idx2b · M 5 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.2696 ms, submit through join 11.0128 ms.
DERIVED scaling factor 0.904596 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 986.12 | 0.00 | 986.12 |
| stage1 routing | 778.17 | 0.00 | 778.17 |
| recur lanes large | 756.28 | 0.00 | 756.28 |
| ffn up | 928.95 | 205.14 | 723.81 |
| combined projections | 1360.01 | 709.97 | 650.04 |
| index | 617.26 | 0.00 | 617.26 |
| collapse | 524.96 | 0.00 | 524.96 |
| expert down | 1150.18 | 663.82 | 486.35 |
| attention | 485.80 | 0.00 | 485.80 |
| tile2d | 340.60 | 0.00 | 340.60 |
| host | 256.81 | 0.00 | 256.81 |
| expert up | 694.62 | 474.68 | 219.94 |
| norm3072 | 205.81 | 0.00 | 205.81 |
| latent down | 362.27 | 172.79 | 189.49 |
| open projections | 467.31 | 279.17 | 188.14 |
| attention output | 246.63 | 108.57 | 138.06 |
| ep | 127.01 | 0.00 | 127.01 |
| stage2 expert up | 296.16 | 188.55 | 107.62 |
| vocabulary | 416.01 | 330.91 | 85.09 |
| index projection | 86.12 | 15.51 | 70.61 |
| ffn down | 123.06 | 62.04 | 61.02 |
| group | 36.18 | 0.00 | 36.18 |
| embedding open | 23.27 | 0.00 | 23.27 |
